#!/usr/bin/env python3
"""Hardened Google Colab CLI runner for Phase 12 Router v2 (`Qwen/Qwen3.5-2B`).

Designed for **both** local laptops and cloud devboxes that may suspend between user turns:
- Runs training + post-training GPU held-out UiPad QA/qualitative eval + `best_lora.tar.gz`
  packaging **directly inside the Colab Jupyter kernel** (blocking `colab exec --timeout 0`)
  so Colab's activity-based liveness monitor sees a continuously **busy** kernel and keeps
  the GPU VM running autonomously even if the client WebSocket disconnects!
- Monitors live logs and collects finished artifacts over Colab's Jupyter **Contents HTTP
  REST API** (`colab download`), which works instantaneously even while the kernel is busy.
- Keeps a configurable post-completion grace window (`--grace-minutes 90`) after writing
  `REMOTE_DONE.json` so Colab never reaps `best_lora.tar.gz` before collection, and tears
  down the VM immediately upon `--collect` (or immediately when running synchronously).

Usage:
    # Acquire GPU (A100/L4/G4 -> fallback T4), launch busy-kernel training, wait & collect
    .venv/bin/python -u scripts/phase12_colab_train.py

    # Check live training progress (and auto-download + stop VM if finished!)
    .venv/bin/python -u scripts/phase12_colab_train.py --collect
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.colab_poll_and_train import (  # noqa: E402
    AcquiredSession,
    _stream_colab_exec,
    build_workspace_bundle,
    check_session_exists,
    fetch_ccu_info,
    inspect_remote_gpu,
    poll_until_gpu_available,
    stop_session,
)


def resolve_colab_bin() -> str:
    """Find the `colab` CLI on PATH or alongside the active Python interpreter."""
    found = shutil.which("colab")
    if found:
        return found
    for cand in (
        Path(sys.executable).parent / "colab",
        Path(sys.prefix) / "bin" / "colab",
    ):
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    raise RuntimeError(
        "`colab` CLI not found. Install it with: pip install google-colab-cli"
    )


def _download_http(
    colab_bin: str,
    session_name: str,
    remote_path: str,
    local_path: Path,
    *,
    timeout_s: int = 180,
) -> bool:
    """Download a file via Colab's Jupyter Contents HTTP API (works while kernel is busy)."""
    local_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        proc = subprocess.run(
            [colab_bin, "download", "-s", session_name, remote_path, str(local_path)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        return proc.returncode == 0 and local_path.is_file()
    except Exception:
        return False


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _remote_gpu_eval_script(
    *,
    model_id: str,
    lora_dir: str,
    eval_jsonl: str,
    out_json: str,
) -> str:
    """Return a self-contained remote Python script that evaluates `best_lora` on GPU."""
    return f"""
import json, os, re, sys, time
from pathlib import Path
if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())
import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer

from mantis.runner.ax_grounding import LiveAXElement
from mantis.runner.ax_serializer import (
    CODE_TO_ROUTE,
    NONE_ELEMENT_ID,
    ROUTE_CODES,
    build_answer_suffix,
    build_argument_suffix,
    build_decide_suffix,
    build_router_suffix,
    serialize_screen_prefix,
)
from mantis.train.router_trainer import (
    evaluate_router_model,
    load_jsonl_rows,
    load_qwen3_5_text_causal_lm,
)

model_id = {model_id!r}
lora_dir = Path({lora_dir!r})
eval_jsonl = Path({eval_jsonl!r})
out_json = Path({out_json!r})

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
dtype = (
    torch.bfloat16
    if (device.type == 'cuda' and torch.cuda.get_device_capability(0)[0] >= 8)
    else (torch.float16 if device.type == 'cuda' else torch.float32)
)

print(f'[gpu-eval] Loading {{model_id}} + merging {{lora_dir}} on {{device}} ({{dtype}})...', flush=True)
t0 = time.perf_counter()
tokenizer = AutoTokenizer.from_pretrained(lora_dir)
model = load_qwen3_5_text_causal_lm(model_id, dtype=dtype)
lora_cfg = json.loads((lora_dir / 'lora_config.json').read_text(encoding='utf-8'))
scaling = float(lora_cfg.get('scaling', float(lora_cfg.get('alpha', 32.0)) / float(lora_cfg.get('rank', 16))))
adapters = load_file(str(lora_dir / 'lora_adapters.safetensors'))

merged_n = 0
for k, a_t in adapters.items():
    if not k.endswith('.lora_A'):
        continue
    mod_name = k[:-len('.lora_A')]
    b_t = adapters[f'{{mod_name}}.lora_B']
    mod = model.get_submodule(mod_name)
    delta = (b_t.float() @ a_t.float()) * scaling
    mod.weight.data = (mod.weight.data.float() + delta).to(dtype=mod.weight.dtype)
    merged_n += 1

model.to(device)
model.eval()
print(f'[gpu-eval] Merged {{merged_n}} LoRA projections in {{time.perf_counter() - t0:.1f}}s', flush=True)

eval_rows = load_jsonl_rows(eval_jsonl)
scored_metrics = evaluate_router_model(
    model, tokenizer, eval_rows, device=device, max_seq_len=1024, batch_size=4
)
print('[gpu-eval] 1-token held-out UiPad:', json.dumps(scored_metrics), flush=True)

def _norm(s: str) -> str:
    return ' '.join(re.findall(r'[a-z0-9$.%₹]+', (s or '').strip().lower()))

def _token_f1(pred: str, gold: str) -> float:
    pt = _norm(pred).split()
    gt = _norm(gold).split()
    if not pt and not gt:
        return 1.0
    if not pt or not gt:
        return 0.0
    from collections import Counter
    common = sum((Counter(pt) & Counter(gt)).values())
    if common == 0:
        return 0.0
    p = common / len(pt)
    r = common / len(gt)
    return 2 * p * r / (p + r)

eos_ids = [int(tokenizer.eos_token_id)]
im_end = tokenizer.convert_tokens_to_ids('<|im_end|>')
if isinstance(im_end, int) and im_end >= 0 and im_end not in eos_ids:
    eos_ids.append(im_end)

@torch.no_grad()
def _greedy_gen(prompt: str, max_new_tokens: int = 32) -> str:
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    if len(ids) > 992:
        ids = ids[:48] + ids[-(992 - 48):]
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(
        input_ids=inp,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        eos_token_id=eos_ids,
        pad_token_id=int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_ids[0]),
    )
    gen_ids = out[0, len(ids):].tolist()
    while gen_ids and gen_ids[-1] in eos_ids:
        gen_ids.pop()
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

@torch.no_grad()
def _score_1tok(prompt: str, candidates: dict[str, int]) -> tuple[str, float]:
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    if len(ids) > 1024:
        ids = ids[:48] + ids[-(1024 - 48):]
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    hidden = model.model(input_ids=inp, use_cache=False).last_hidden_state
    logits = model.lm_head(hidden[0, -1]).float()
    c_keys = list(candidates.keys())
    c_ids = torch.tensor([candidates[k] for k in c_keys], dtype=torch.long, device=device)
    probs = torch.softmax(logits[c_ids], dim=-1).tolist()
    best_i = max(range(len(c_keys)), key=lambda i: probs[i])
    return c_keys[best_i], round(float(probs[best_i]), 4)

ans_rows = [r for r in eval_rows if r.get('task') == 'answer']
ans_exact, ans_norm, f1_sum = 0, 0, 0.0
ans_samples = []
for idx, r in enumerate(ans_rows):
    pred = _greedy_gen(f"{{r['prefix']}}{{r['suffix']}}", max_new_tokens=32)
    gt = str(r['target'])
    if pred.strip().lower() == gt.strip().lower():
        ans_exact += 1
    if _norm(pred) == _norm(gt):
        ans_norm += 1
    f1_sum += _token_f1(pred, gt)
    if idx < 15:
        ans_samples.append({{'pred': pred, 'target': gt}})

scored_metrics['answer_n'] = len(ans_rows)
scored_metrics['answer_exact_acc'] = round(100.0 * ans_exact / max(1, len(ans_rows)), 2) if ans_rows else 0.0
scored_metrics['answer_norm_acc'] = round(100.0 * ans_norm / max(1, len(ans_rows)), 2) if ans_rows else 0.0
scored_metrics['answer_token_f1'] = round(100.0 * f1_sum / max(1, len(ans_rows)), 2) if ans_rows else 0.0
print(
    f"[gpu-eval] UiPad QA (n={{len(ans_rows)}}): exact={{scored_metrics['answer_exact_acc']}}% "
    f"norm={{scored_metrics['answer_norm_acc']}}% f1={{scored_metrics['answer_token_f1']}}%",
    flush=True,
)

def _tok1(s: str) -> int:
    ids = tokenizer.encode(s, add_special_tokens=False)
    assert len(ids) == 1, f'Expected 1 token for {{s!r}}, got {{ids}}'
    return int(ids[0])

route_toks = {{c: _tok1(c) for c in ROUTE_CODES}}
qual = []

amz_els = [
    LiveAXElement('AXTabButton', 'AXTabButton', 'Amazon.in: Online Shopping', '', (80, 12, 220, 28)),
    LiveAXElement('AXTextField', '', 'Address and search bar', '', (160, 52, 620, 28)),
    LiveAXElement('AXSearchField', '', 'Search Amazon.in', 'Search Amazon.in', (280, 112, 520, 36), in_web_area=True),
    LiveAXElement('AXButton', '', 'Cart', '', (1120, 112, 70, 36), in_web_area=True),
]
amz_req = 'Can you search for mobiles here in Amazon?'
amz_scr = serialize_screen_prefix('Google Chrome', amz_els, query=amz_req)
r_code, r_conf = _score_1tok(amz_scr.prefix_text + build_router_suffix(amz_req), route_toks)
r_name = CODE_TO_ROUTE[r_code]
cand_ids = {{e.element_id: _tok1(e.element_id) for e in amz_scr.elements}}
cand_ids[NONE_ELEMENT_ID] = _tok1(NONE_ELEMENT_ID)
d_id, d_conf = _score_1tok(amz_scr.prefix_text + build_decide_suffix(amz_req), cand_ids)
d_el = amz_scr.id_to_element.get(d_id)
arg = _greedy_gen(amz_scr.prefix_text + build_argument_suffix(amz_req, 'type'), max_new_tokens=24)
qual.append({{
    'name': 'amazon_conversational_search',
    'passed': (r_name == 'type' and d_el is not None and 'amazon' in d_el.label.lower() and arg.strip().lower() == 'mobiles'),
    'route': r_name, 'route_conf': r_conf, 'element': d_el.label if d_el else d_id, 'argument': arg,
}})

sidebar = [
    LiveAXElement('AXSearchField', '', 'Search', '', (20, 56, 200, 26)),
    LiveAXElement('AXRow', '', 'Wi-Fi', '', (20, 108, 200, 28)),
    LiveAXElement('AXRow', '', 'Bluetooth', '', (20, 140, 200, 28)),
    LiveAXElement('AXRow', '', 'Appearance', '', (20, 172, 200, 28)),
]
bt_req = 'Can you turn my Bluetooth off?'
s0 = serialize_screen_prefix('System Settings', sidebar + [LiveAXElement('AXButton', '', 'About', '', (320, 110, 220, 30))], query=bt_req)
s1 = serialize_screen_prefix('System Settings', sidebar + [LiveAXElement('AXSwitch', 'AXSwitch', 'Bluetooth', '', (560, 110, 44, 24), value='on')], query=bt_req)
s2 = serialize_screen_prefix('System Settings', sidebar + [LiveAXElement('AXSwitch', 'AXSwitch', 'Bluetooth', '', (560, 110, 44, 24), value='off')], query=bt_req)

r0c, r0p = _score_1tok(s0.prefix_text + build_router_suffix(bt_req, history=[]), route_toks)
c0 = {{e.element_id: _tok1(e.element_id) for e in s0.elements}}; c0[NONE_ELEMENT_ID] = _tok1(NONE_ELEMENT_ID)
d0id, _ = _score_1tok(s0.prefix_text + build_decide_suffix(bt_req, history=[]), c0)
d0el = s0.id_to_element.get(d0id)

h1 = ['clicked Bluetooth [row]']
r1c, r1p = _score_1tok(s1.prefix_text + build_router_suffix(bt_req, history=h1), route_toks)
c1 = {{e.element_id: _tok1(e.element_id) for e in s1.elements}}; c1[NONE_ELEMENT_ID] = _tok1(NONE_ELEMENT_ID)
d1id, _ = _score_1tok(s1.prefix_text + build_decide_suffix(bt_req, history=h1), c1)
d1el = s1.id_to_element.get(d1id)

h2 = ['clicked Bluetooth [row]', 'clicked Bluetooth [switch]']
r2c, r2p = _score_1tok(s2.prefix_text + build_router_suffix(bt_req, history=h2), route_toks)

qual.append({{
    'name': 'settings_bluetooth_2step_to_done',
    'passed': (
        CODE_TO_ROUTE[r0c] == 'click' and d0el is not None and d0el.role == 'AXRow' and d0el.label == 'Bluetooth'
        and CODE_TO_ROUTE[r1c] == 'click' and d1el is not None and d1el.role == 'AXSwitch' and d1el.label == 'Bluetooth'
        and CODE_TO_ROUTE[r2c] == 'done'
    ),
    'step0': {{'route': CODE_TO_ROUTE[r0c], 'conf': r0p, 'target': f'{{d0el.label}} [{{d0el.role_short}}]' if d0el else d0id}},
    'step1': {{'route': CODE_TO_ROUTE[r1c], 'conf': r1p, 'target': f'{{d1el.label}} [{{d1el.role_short}}]' if d1el else d1id}},
    'step2': {{'route': CODE_TO_ROUTE[r2c], 'conf': r2p}},
}})

ocr_req = 'What is the price of this MacBook Air?'
ocr_static = [
    'Apple MacBook Air 13-inch (M4, 16GB RAM, 256GB SSD)',
    'Price: $999.00 · List Price: $1,099.00',
    'In Stock · FREE delivery Tomorrow',
]
ocr_scr = serialize_screen_prefix('Google Chrome', [], query=ocr_req, static_texts=ocr_static)
oc, op = _score_1tok(ocr_scr.prefix_text + build_router_suffix(ocr_req), route_toks)
oans = _greedy_gen(ocr_scr.prefix_text + build_answer_suffix(ocr_req), max_new_tokens=32)
qual.append({{
    'name': 'ocr_screen_qa_price',
    'passed': CODE_TO_ROUTE[oc] == 'answer' and '999' in oans,
    'route': CODE_TO_ROUTE[oc], 'route_conf': op, 'answer': oans,
}})

dup_els = [
    LiveAXElement('AXButton', '', 'Add to Cart', '', (320, 520, 110, 34), in_web_area=True, row_context='Wood-Fired Oven'),
    LiveAXElement('AXButton', '', 'Add to Cart', '', (720, 520, 110, 34), in_web_area=True, row_context='Gas Tabletop Oven'),
]
ask_req = 'Click Add to Cart'
dup_scr = serialize_screen_prefix('Google Chrome', dup_els, query=ask_req)
ac, ap = _score_1tok(dup_scr.prefix_text + build_router_suffix(ask_req), route_toks)
qual.append({{
    'name': 'ambiguous_ask',
    'passed': CODE_TO_ROUTE[ac] == 'ask',
    'route': CODE_TO_ROUTE[ac], 'route_conf': ap,
}})

mail_els = [
    LiveAXElement('AXButton', '', 'Archive', '', (100, 44, 60, 28)),
    LiveAXElement('AXButton', '', 'Forward', '', (310, 44, 60, 28)),
    LiveAXElement('AXSearchField', '', 'Search Mail', '', (600, 44, 220, 26)),
]
dec_req = 'Turn off Airplane Mode'
mail_scr = serialize_screen_prefix('Mail', mail_els, query=dec_req)
dc, dp = _score_1tok(mail_scr.prefix_text + build_router_suffix(dec_req), route_toks)
cm = {{e.element_id: _tok1(e.element_id) for e in mail_scr.elements}}; cm[NONE_ELEMENT_ID] = _tok1(NONE_ELEMENT_ID)
md, _ = _score_1tok(mail_scr.prefix_text + build_decide_suffix(dec_req), cm)
qual.append({{
    'name': 'safe_decline',
    'passed': CODE_TO_ROUTE[dc] == 'decline' and md == NONE_ELEMENT_ID,
    'route': CODE_TO_ROUTE[dc], 'route_conf': dp, 'decide': md,
}})

payload = {{
    'model_id': model_id,
    'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
    'dtype': str(dtype),
    'uipad_test_gpu': scored_metrics,
    'qualitative_checks': qual,
    'qualitative_passed': sum(int(q['passed']) for q in qual),
    'qualitative_total': len(qual),
    'qa_samples': ans_samples,
}}
out_json.write_text(json.dumps(payload, indent=2) + '\\n', encoding='utf-8')
print('[gpu-eval] Qualitative summary:', f"{{payload['qualitative_passed']}}/{{payload['qualitative_total']}}", flush=True)
for q in qual:
    print('  ', 'PASS' if q['passed'] else 'FAIL', q, flush=True)
"""


def _remote_autonomous_runner_script(
    *,
    remote_work: str,
    remote_data_abs: str,
    remote_out: str,
    remote_log: str,
    train_cmd: list[str],
    eval_script_remote: str,
    done_json_remote: str,
    grace_minutes: int,
    hf_repo_id: str | None = None,
    hf_token_file: str | None = None,
) -> str:
    """Script executed directly inside the Colab Jupyter kernel so the kernel stays BUSY end-to-end."""
    return f"""
import hashlib, json, os, subprocess, sys, tarfile, threading, time
from pathlib import Path

os.chdir({remote_work!r})
out_dir = Path({remote_out!r})
data_dir = Path({remote_data_abs!r})
log_path = Path({remote_log!r})
done_path = Path({done_json_remote!r})
hf_repo_id = {hf_repo_id!r}
hf_token_path = Path({hf_token_file!r}) if {hf_token_file!r} else None
out_dir.mkdir(parents=True, exist_ok=True)
log_path.parent.mkdir(parents=True, exist_ok=True)

hf_token = None
if hf_token_path is not None and hf_token_path.is_file():
    hf_token = hf_token_path.read_text(encoding='utf-8').strip() or None

def _log(msg: str) -> None:
    line = msg if msg.endswith('\\n') else (msg + '\\n')
    sys.stdout.write(line)
    sys.stdout.flush()
    with log_path.open('a', encoding='utf-8', errors='replace') as lf:
        lf.write(line)

def _pack_archive(archive_path: Path, lora_subdir: str = 'best_lora') -> tuple[int, str]:
    tmp = archive_path.with_suffix('.tmp.tar.gz')
    with tarfile.open(tmp, 'w:gz') as tf:
        for fname in ('train_summary.json', 'metrics.jsonl', 'gpu_eval_and_qualitative.json'):
            p = out_dir / fname
            if p.is_file():
                tf.add(p, arcname=fname)
        for fname in ('manifest.json', 'eval_uipad_test.jsonl'):
            p = data_dir / fname
            if p.is_file():
                tf.add(p, arcname=fname)
        lora_dir = out_dir / lora_subdir
        assert lora_dir.is_dir(), f'Missing {{lora_dir}}'
        for p in sorted(lora_dir.rglob('*')):
            if p.is_file():
                tf.add(p, arcname=str(p.relative_to(out_dir)))
    tmp.replace(archive_path)
    h = hashlib.sha256()
    with archive_path.open('rb') as af:
        for chunk in iter(lambda: af.read(1024 * 1024), b''):
            h.update(chunk)
    return archive_path.stat().st_size, h.hexdigest()

def _upload_hf_file(local_p: Path, path_in_repo: str, commit_msg: str) -> bool:
    if not (hf_repo_id and hf_token and local_p.is_file()):
        return False
    try:
        from huggingface_hub import HfApi
        api = HfApi(token=hf_token)
        api.upload_file(
            path_or_fileobj=str(local_p),
            path_in_repo=path_in_repo,
            repo_id=hf_repo_id,
            repo_type='model',
            commit_message=commit_msg,
        )
        _log(f'[hf-upload] Uploaded {{path_in_repo}} ({{local_p.stat().st_size / 1e6:.2f}} MB) -> {{hf_repo_id}}')
        return True
    except Exception as exc:
        _log(f'[hf-upload warn] Failed uploading {{path_in_repo}}: {{type(exc).__name__}}: {{exc}}')
        return False

def _run_step(name: str, cmd: list[str]) -> int:
    _log(f'[autonomous] Starting {{name}}: ' + ' '.join(cmd))
    env = os.environ.copy()
    if hf_token:
        env['HF_TOKEN'] = hf_token
    proc = subprocess.Popen(
        cmd,
        cwd={remote_work!r},
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    with log_path.open('a', encoding='utf-8', errors='replace') as lf:
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lf.write(line)
            lf.flush()
    rc = proc.wait()
    _log(f'[autonomous] Finished {{name}} (exit={{rc}})')
    return rc

# Background thread inside Colab that pushes BOTH periodic latest_lora (every --save-every steps)
# AND improving best_lora checkpoints + metrics.jsonl to HF Hub so disconnects never lose work!
stop_watcher = threading.Event()
def _ckpt_hf_watcher() -> None:
    if not (hf_repo_id and hf_token):
        return
    tracked = [
        ('latest_lora', 'latest_lora.tar.gz'),
        ('best_lora', 'best_lora.tar.gz'),
    ]
    last_mtimes = {{sub: 0.0 for sub, _ in tracked}}
    while not stop_watcher.is_set():
        stop_watcher.wait(20.0)
        if stop_watcher.is_set():
            break
        for sub, remote_name in tracked:
            adapter_file = out_dir / sub / 'lora_adapters.safetensors'
            try:
                if adapter_file.is_file():
                    mt = adapter_file.stat().st_mtime
                    if mt > last_mtimes[sub] + 1.0:
                        time.sleep(2.5)  # let metadata/tokenizer finish writing
                        snap = out_dir / f'{{sub}}_ckpt_sync.tar.gz'
                        sz, sha = _pack_archive(snap, lora_subdir=sub)
                        if _upload_hf_file(snap, remote_name, f'Sync {{sub}} (sha256={{sha[:12]}})'):
                            _upload_hf_file(out_dir / 'metrics.jsonl', 'metrics.jsonl', 'Sync metrics.jsonl')
                            _upload_hf_file(log_path, 'train_remote.log', 'Sync train_remote.log')
                            last_mtimes[sub] = mt
                        snap.unlink(missing_ok=True)
            except Exception as exc:
                _log(f'[hf-watcher warn] {{sub}}: {{type(exc).__name__}}: {{exc}}')

t0 = time.time()
watcher = threading.Thread(target=_ckpt_hf_watcher, daemon=True)
watcher.start()
hf_final_uploaded = False
try:
    if hf_repo_id and hf_token:
        import torch as _t
        st_file = out_dir / 'train_status.json'
        st_file.write_text(
            json.dumps(
                {{
                    'status': 'RUNNING',
                    'gpu': _t.cuda.get_device_name(0) if _t.cuda.is_available() else 'cpu',
                    'started_epoch_s': round(t0, 1),
                    'train_cmd': {train_cmd!r},
                }},
                indent=2,
            ) + '\\n',
            encoding='utf-8',
        )
        ok_st = _upload_hf_file(st_file, 'train_status.json', 'Colab training run started')
        if not ok_st:
            raise RuntimeError('Colab->HF startup upload test failed; aborting before burning GPU time')

    rc_train = _run_step('training', {train_cmd!r})
    stop_watcher.set()
    watcher.join(timeout=60)
    if rc_train != 0:
        raise RuntimeError(f'Training failed with exit code {{rc_train}}')

    rc_eval = _run_step('gpu_eval', [sys.executable, '-u', {eval_script_remote!r}])
    if rc_eval != 0:
        _log(f'[autonomous warn] GPU eval exited with {{rc_eval}}; packaging LoRA anyway.')

    archive = out_dir / 'best_lora.tar.gz'
    sz, sha = _pack_archive(archive)
    _log(f'[autonomous] Packaged {{archive}} ({{sz / 1e6:.2f}} MB) sha256={{sha}}')

    done_payload = {{
        'status': 'DONE',
        'archive': str(archive),
        'size_bytes': sz,
        'sha256': sha,
        'eval_rc': rc_eval,
        'hf_repo_id': hf_repo_id,
        'elapsed_s': round(time.time() - t0, 1),
    }}
    done_path.write_text(json.dumps(done_payload, indent=2) + '\\n', encoding='utf-8')
    _log('[autonomous] REMOTE_DONE_WRITTEN')

    if hf_repo_id and hf_token:
        ok_arc = _upload_hf_file(archive, 'best_lora.tar.gz', f'Final Phase 12 Router v2 2B LoRA (sha256={{sha[:12]}})')
        _upload_hf_file(out_dir / 'train_summary.json', 'train_summary.json', 'Final train_summary.json')
        _upload_hf_file(out_dir / 'metrics.jsonl', 'metrics.jsonl', 'Final metrics.jsonl')
        _upload_hf_file(out_dir / 'gpu_eval_and_qualitative.json', 'gpu_eval_and_qualitative.json', 'Final GPU eval & qualitative checks')
        _upload_hf_file(data_dir / 'manifest.json', 'manifest.json', 'Dataset manifest & leak check')
        _upload_hf_file(log_path, 'train_remote.log', 'Final training log')
        done_payload['hf_uploaded'] = bool(ok_arc)
        done_path.write_text(json.dumps(done_payload, indent=2) + '\\n', encoding='utf-8')
        ok_done = _upload_hf_file(done_path, 'REMOTE_DONE.json', 'Final REMOTE_DONE.json')
        hf_final_uploaded = bool(ok_arc and ok_done)
        _log(f'[autonomous] HF_FINAL_UPLOADED={{hf_final_uploaded}} repo=https://huggingface.co/{{hf_repo_id}}')

    if hf_final_uploaded:
        _log('[autonomous] All artifacts verified on Hugging Face Hub! Self-terminating Colab runtime in 15s to save CUs...')
        time.sleep(15)
        try:
            from google.colab import runtime as _colab_runtime
            _colab_runtime.unassign()
        except Exception as _uexc:
            _log(f'[autonomous] runtime.unassign() unavailable ({{_uexc}}); exiting cleanly.')
    else:
        grace_s = max(0, int({grace_minutes!r}) * 60)
        waited = 0
        stop_flag = out_dir / 'STOP_GRACE'
        while waited < grace_s and not stop_flag.exists():
            time.sleep(30)
            waited += 30
            if waited % 120 == 0:
                _log(f'[autonomous] Waiting for artifact collection ({{waited // 60}}/{{grace_s // 60}}m)...')
except Exception as exc:
    stop_watcher.set()
    _log(f'[autonomous ERROR] {{type(exc).__name__}}: {{exc}}')
    done_path.write_text(
        json.dumps({{'status': 'FAILED', 'error': f'{{type(exc).__name__}}: {{exc}}', 'elapsed_s': round(time.time() - t0, 1)}}, indent=2) + '\\n',
        encoding='utf-8',
    )
    if hf_repo_id and hf_token:
        _upload_hf_file(log_path, 'train_remote.log', 'Failed run training log')
        _upload_hf_file(done_path, 'REMOTE_DONE.json', 'Failed run REMOTE_DONE.json')
    raise
finally:
    stop_watcher.set()
    if hf_token_path is not None and hf_token_path.exists():
        try:
            hf_token_path.unlink()
        except Exception:
            pass
"""


def collect_session(
    colab_bin: str,
    *,
    session_name: str,
    run_name: str,
    stop_when_done: bool = True,
) -> dict[str, Any]:
    """Inspect a live busy-kernel Colab session via HTTP Contents API; collect & stop if finished."""
    remote_work = "/content/mantis"
    remote_out = f"{remote_work}/outputs/{run_name}"
    remote_log = f"{remote_work}/logs/{run_name}_remote.log"
    done_json_remote = f"{remote_out}/REMOTE_DONE.json"
    local_out_dir = Path("artifacts/phase12") / run_name
    local_log = Path("logs") / f"remote_{run_name}.log"
    status_json = Path("logs") / f"status_{run_name}.json"

    if not check_session_exists(colab_bin, session_name):
        return {"alive": False, "status": "NO_SESSION", "session_name": session_name}

    has_log = _download_http(colab_bin, session_name, remote_log, local_log, timeout_s=60)
    tail_lines: list[str] = []
    if has_log:
        lines = local_log.read_text(encoding="utf-8", errors="replace").splitlines()
        tail_lines = lines[-30:]

    local_done = local_out_dir / "REMOTE_DONE.json"
    has_done = _download_http(colab_bin, session_name, done_json_remote, local_done, timeout_s=60)
    if not has_done:
        return {
            "alive": True,
            "status": "RUNNING",
            "session_name": session_name,
            "local_log": str(local_log) if has_log else None,
            "tail": tail_lines,
        }

    done_meta = json.loads(local_done.read_text(encoding="utf-8"))
    if done_meta.get("status") != "DONE":
        if stop_when_done:
            stop_session(colab_bin, session_name)
        status_json.write_text(json.dumps({"stage": "FAILED", **done_meta}, indent=2) + "\n", encoding="utf-8")
        return {"alive": True, "status": "FAILED", "meta": done_meta, "tail": tail_lines}

    local_tar = local_out_dir / "best_lora.tar.gz"
    ok = _download_http(
        colab_bin,
        session_name,
        done_meta["archive"],
        local_tar,
        timeout_s=300,
    )
    if not ok:
        raise RuntimeError(f"Failed HTTP download of {done_meta['archive']} from {session_name}")

    got_sha = _sha256_file(local_tar)
    if done_meta.get("sha256") and got_sha != done_meta["sha256"]:
        raise RuntimeError(f"SHA-256 mismatch: got {got_sha} != expected {done_meta['sha256']}")

    with tarfile.open(local_tar, "r:gz") as tf:
        tf.extractall(local_out_dir, filter="data")

    if stop_when_done:
        stop_session(colab_bin, session_name)

    ccu_after = None
    try:
        ccu_after = float(fetch_ccu_info(colab_bin).get("currentBalance", 0.0))
    except Exception:
        pass

    result = {
        "alive": not stop_when_done,
        "status": "COLLECTED",
        "archive": str(local_tar),
        "size_mb": round(local_tar.stat().st_size / 1e6, 2),
        "sha256": got_sha,
        "local_out_dir": str(local_out_dir),
        "balance_after": ccu_after,
        "meta": done_meta,
    }
    status_json.parent.mkdir(parents=True, exist_ok=True)
    status_json.write_text(json.dumps({"stage": "DONE", **result}, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Colab CLI busy-kernel GPU poller & trainer for Phase 12 Router v2 (Qwen/Qwen3.5-2B)"
    )
    parser.add_argument("--run-name", type=str, default="mantis_router_v2_2b")
    parser.add_argument("--session-name", type=str, default="mantis-p12-router-v2")
    parser.add_argument("--collect", action="store_true", help="Check status via HTTP; download & stop if done")
    parser.add_argument("--launch-only", action="store_true", help="Exit after confirming busy-kernel training started")
    parser.add_argument("--reuse-session", action="store_true")
    parser.add_argument("--gpus", type=str, default="A100,L4,G4")
    parser.add_argument("--fallback-gpus", type=str, default="T4")
    parser.add_argument("--prefer-rounds", type=int, default=1)
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-2B")
    parser.add_argument("--data-dir", type=Path, default=Path("data/phase12_router"))
    parser.add_argument("--max-steps", type=int, default=960)
    parser.add_argument("--eval-every", type=int, default=160)
    parser.add_argument("--t4-max-steps", type=int, default=360)
    parser.add_argument("--t4-eval-every", type=int, default=120)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--resume-from-hf", action="store_true", help="Resume from latest_lora.tar.gz/best_lora.tar.gz in --hf-repo if present")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=float, default=32.0)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--interval", type=int, default=25)
    parser.add_argument("--max-wait-minutes", type=float, default=0.0)
    parser.add_argument("--grace-minutes", type=int, default=90)
    parser.add_argument(
        "--hf-repo",
        type=str,
        default="mantis-router-v2-qwen3.5-2b-lora",
        help="Public Hugging Face model repo name (or owner/name) for direct Colab uploads when HF_TOKEN is set",
    )
    parser.add_argument("--keep-session", action="store_true")
    args = parser.parse_args()

    colab_bin = resolve_colab_bin()

    if args.collect:
        res = collect_session(
            colab_bin,
            session_name=args.session_name,
            run_name=args.run_name,
            stop_when_done=not args.keep_session,
        )
        print(json.dumps(res, indent=2), flush=True)
        return

    status_json = Path("logs") / f"status_{args.run_name}.json"

    def _set_status(stage: str, **extra: Any) -> None:
        status_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {"stage": stage, "run_name": args.run_name, **extra}
        status_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # 0. Pre-flight verify Hugging Face write access BEFORE polling or spending any Colab CUs
    hf_token = os.environ.get("HF_TOKEN", "").strip() or None
    hf_repo_id: str | None = None
    if hf_token and args.hf_repo:
        from huggingface_hub import HfApi

        api = HfApi(token=hf_token)
        who = api.whoami()
        username = str(who.get("name") or "").strip()
        if not username:
            raise RuntimeError("HF_TOKEN is valid but could not determine Hugging Face username")
        hf_repo_id = args.hf_repo if "/" in args.hf_repo else f"{username}/{args.hf_repo}"
        api.create_repo(repo_id=hf_repo_id, repo_type="model", private=False, exist_ok=True)
        print(
            f"[hf-preflight] Verified write access -> https://huggingface.co/{hf_repo_id} (public)",
            flush=True,
        )

    # 1. Ensure local Phase 12 dataset exists & passes zero-leak check
    if not (args.data_dir / "train.jsonl").is_file() or not (args.data_dir / "manifest.json").is_file():
        print(f"[phase12] Building Router v2 corpus in {args.data_dir}...", flush=True)
        from mantis.data.router_dataset import build_router_v2_corpus

        manifest = build_router_v2_corpus(args.data_dir, seed=42)
    else:
        manifest = json.loads((args.data_dir / "manifest.json").read_text(encoding="utf-8"))

    leak = manifest.get("leak_check") or {}
    if not leak.get("passed", False):
        raise RuntimeError(f"Dataset leak check failed or missing in {args.data_dir}/manifest.json: {leak}")
    splits = manifest.get("splits") or {}
    print(
        f"[phase12] Verified zero-leak corpus: train={splits.get('train', {}).get('total')} "
        f"val={splits.get('val', {}).get('total')} "
        f"eval_uipad_test={splits.get('eval_uipad_test', {}).get('total')}",
        flush=True,
    )

    ccu_before = fetch_ccu_info(colab_bin)
    bal_before = float(ccu_before.get("currentBalance", 0.0))
    print(
        f"[colab] Balance before Phase 12: {bal_before:.2f} CUs | "
        f"Eligible GPUs: {ccu_before.get('eligibleGpus', [])}",
        flush=True,
    )

    gpu_list = [g.strip().upper() for g in args.gpus.split(",") if g.strip()]
    fallback_list = [
        g.strip().upper()
        for g in args.fallback_gpus.split(",")
        if g.strip() and g.strip().upper() not in gpu_list
    ]
    poll_status = Path("logs") / f"poll_{args.run_name}.json"

    _set_status("POLLING", gpus=gpu_list, fallback_gpus=fallback_list, balance_before=bal_before)
    if args.reuse_session and check_session_exists(colab_bin, args.session_name):
        hw_name, vram_mb = inspect_remote_gpu(colab_bin, args.session_name)
        session = AcquiredSession(
            session_name=args.session_name,
            requested_gpu=gpu_list[0],
            assigned_gpu=hw_name or gpu_list[0],
            rounds_waited=0,
            total_wait_s=0.0,
            balance_before=bal_before,
            gpu_hardware_name=hw_name,
            vram_mb=vram_mb,
            reused=True,
        )
        print(
            f"[colab] Reusing live session `{args.session_name}` ({hw_name}, {vram_mb} MB VRAM)",
            flush=True,
        )
    else:
        session = None
        if fallback_list and args.prefer_rounds > 0:
            try:
                session = poll_until_gpu_available(
                    colab_bin,
                    session_name=args.session_name,
                    gpus=gpu_list,
                    interval_s=float(args.interval),
                    max_rounds=int(args.prefer_rounds),
                    max_wait_minutes=float(args.max_wait_minutes),
                    status_file=poll_status,
                    notify=True,
                )
            except TimeoutError:
                expanded = gpu_list + fallback_list
                print(
                    f"[colab] Primary GPUs ({','.join(gpu_list)}) unavailable after "
                    f"{args.prefer_rounds} rounds; expanding poll list to {','.join(expanded)}...",
                    flush=True,
                )
                gpu_list = expanded
        if session is None:
            session = poll_until_gpu_available(
                colab_bin,
                session_name=args.session_name,
                gpus=gpu_list,
                interval_s=float(args.interval),
                max_wait_minutes=float(args.max_wait_minutes),
                status_file=poll_status,
                notify=True,
            )

    assigned_upper = f"{session.assigned_gpu} {session.gpu_hardware_name or ''}".upper()
    is_t4 = "T4" in assigned_upper
    eff_max_steps = min(args.max_steps, args.t4_max_steps) if is_t4 else args.max_steps
    eff_eval_every = min(args.eval_every, args.t4_eval_every) if is_t4 else args.eval_every
    _set_status(
        "ACQUIRED",
        gpu=session.assigned_gpu,
        gpu_hardware_name=session.gpu_hardware_name,
        vram_mb=session.vram_mb,
        max_steps=eff_max_steps,
        eval_every=eff_eval_every,
        browser_url=session.browser_url,
    )
    print(
        f"[phase12] Active GPU: {session.assigned_gpu} ({session.gpu_hardware_name}, {session.vram_mb} MB) "
        f"-> max_steps={eff_max_steps}, eval_every={eff_eval_every}",
        flush=True,
    )

    log_file = Path("logs") / f"colab_{args.run_name}.log"
    local_out_dir = Path("artifacts/phase12") / args.run_name
    local_out_dir.mkdir(parents=True, exist_ok=True)
    remote_work = "/content/mantis"
    remote_data_rel = "data/phase12_router"
    remote_data_abs = f"{remote_work}/{remote_data_rel}"
    remote_out = f"{remote_work}/outputs/{args.run_name}"
    remote_log = f"{remote_work}/logs/{args.run_name}_remote.log"
    eval_script_remote = f"{remote_out}/run_gpu_eval.py"
    eval_json_remote = f"{remote_out}/gpu_eval_and_qualitative.json"
    done_json_remote = f"{remote_out}/REMOTE_DONE.json"
    runner_script_remote = f"{remote_out}/run_autonomous.py"

    launched_autonomous = False
    try:
        _set_status("UPLOADING", gpu=session.assigned_gpu, gpu_hardware_name=session.gpu_hardware_name)
        with tempfile.TemporaryDirectory(prefix="mantis_p12_") as tmpdir:
            code_tar = Path(tmpdir) / "mantis_code.tar.gz"
            build_workspace_bundle(_REPO_ROOT, code_tar, include_pilot_train=False)

            data_tar = Path(tmpdir) / "phase12_data.tar.gz"
            with tarfile.open(data_tar, "w:gz") as tf:
                for fname in ("train.jsonl", "val.jsonl", "eval_uipad_test.jsonl", "manifest.json"):
                    p = args.data_dir / fname
                    if p.is_file():
                        tf.add(p, arcname=f"{remote_data_rel}/{fname}")

            for local_p, remote_p in (
                (code_tar, "/content/mantis_code.tar.gz"),
                (data_tar, "/content/phase12_data.tar.gz"),
            ):
                sz_mb = local_p.stat().st_size / (1024 * 1024)
                print(f"[colab] Uploading {local_p.name} ({sz_mb:.2f} MB) -> {remote_p}...", flush=True)
                up = subprocess.run(
                    [colab_bin, "upload", "-s", session.session_name, str(local_p), remote_p],
                    capture_output=True,
                    text=True,
                    timeout=300,
                )
                if up.returncode != 0:
                    raise RuntimeError(f"Upload failed for {local_p.name}: {up.stderr or up.stdout}")

            remote_hf_token_file: str | None = None
            if hf_token and hf_repo_id:
                tok_tmp = Path(tmpdir) / ".hf_token"
                tok_tmp.write_text(hf_token + "\n", encoding="utf-8")
                os.chmod(tok_tmp, 0o600)
                remote_hf_token_file = "/content/.mantis_hf_token"
                up_tok = subprocess.run(
                    [colab_bin, "upload", "-s", session.session_name, str(tok_tmp), remote_hf_token_file],
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                if up_tok.returncode != 0:
                    raise RuntimeError(f"Failed uploading HF token file: {up_tok.stderr or up_tok.stdout}")
                print(f"[colab] Staged HF write token on VM for direct upload -> {hf_repo_id}", flush=True)

        _set_status("BOOTSTRAPPING", gpu=session.assigned_gpu, gpu_hardware_name=session.gpu_hardware_name, hf_repo_id=hf_repo_id)

        remote_resume_dir = f"{remote_work}/resume_lora"
        train_cmd = [
            "python3",
            "-u",
            "scripts/phase10_train_router.py",
            "--train",
            "--model-id",
            args.model_id,
            "--data-dir",
            remote_data_abs,
            "--output-dir",
            remote_out,
            "--max-steps",
            str(eff_max_steps),
            "--eval-every",
            str(eff_eval_every),
            "--save-every",
            str(args.save_every),
            "--batch-size",
            str(args.batch_size),
            "--grad-accum",
            str(args.grad_accum),
            "--lr",
            str(args.lr),
            "--lora-rank",
            str(args.lora_rank),
            "--lora-alpha",
            str(args.lora_alpha),
            "--max-seq-len",
            str(args.max_seq_len),
            "--no-save-merged",
        ]
        if args.resume_from_hf and hf_repo_id:
            train_cmd.extend(["--resume-from", remote_resume_dir])

        eval_body = _remote_gpu_eval_script(
            model_id=args.model_id,
            lora_dir=f"{remote_out}/best_lora",
            eval_jsonl=f"{remote_data_abs}/eval_uipad_test.jsonl",
            out_json=eval_json_remote,
        )
        runner_body = _remote_autonomous_runner_script(
            remote_work=remote_work,
            remote_data_abs=remote_data_abs,
            remote_out=remote_out,
            remote_log=remote_log,
            train_cmd=train_cmd,
            eval_script_remote=eval_script_remote,
            done_json_remote=done_json_remote,
            grace_minutes=args.grace_minutes,
            hf_repo_id=hf_repo_id,
            hf_token_file=remote_hf_token_file,
        )

        resume_bootstrap_block = ""
        if args.resume_from_hf and hf_repo_id:
            resume_bootstrap_block = f"""
from huggingface_hub import hf_hub_download
tok_val = Path({remote_hf_token_file!r}).read_text(encoding='utf-8').strip() if ({remote_hf_token_file!r} and os.path.exists({remote_hf_token_file!r})) else None
resumed_ok = False
for _cand in ('latest_lora.tar.gz', 'best_lora.tar.gz'):
    try:
        _dl = hf_hub_download(repo_id={hf_repo_id!r}, filename=_cand, repo_type='model', token=tok_val)
        os.makedirs({remote_resume_dir!r}, exist_ok=True)
        with tarfile.open(_dl, 'r:gz') as _tf:
            _tf.extractall({remote_resume_dir!r}, filter='data')
        print(f'[remote] Downloaded & extracted HF resume checkpoint {{_cand}} -> {remote_resume_dir}', flush=True)
        resumed_ok = True
        break
    except Exception as _rexc:
        print(f'[remote] HF resume candidate {{_cand}} unavailable ({{type(_rexc).__name__}})', flush=True)
if not resumed_ok:
    raise RuntimeError('--resume-from-hf requested, but neither latest_lora.tar.gz nor best_lora.tar.gz found in {hf_repo_id}')
"""

        bootstrap_code = f"""
import os, subprocess, sys, tarfile
from pathlib import Path
if {remote_hf_token_file!r} and os.path.exists({remote_hf_token_file!r}):
    os.chmod({remote_hf_token_file!r}, 0o600)
os.makedirs({remote_work!r}, exist_ok=True)
os.makedirs({remote_out!r}, exist_ok=True)
with tarfile.open('/content/mantis_code.tar.gz', 'r:gz') as tf:
    tf.extractall({remote_work!r}, filter='data')
with tarfile.open('/content/phase12_data.tar.gz', 'r:gz') as tf:
    tf.extractall({remote_work!r}, filter='data')
os.chdir({remote_work!r})
subprocess.check_call([
    sys.executable, '-m', 'pip', 'install', '-q', '--upgrade',
    'transformers>=5.0.0', 'safetensors>=0.4.0', 'accelerate>=1.2.0',
    'huggingface_hub>=0.29.0', 'psutil>=7.0.0'
])
{resume_bootstrap_block}
Path({eval_script_remote!r}).write_text({eval_body!r}, encoding='utf-8')
Path({runner_script_remote!r}).write_text({runner_body!r}, encoding='utf-8')
for old in ({remote_log!r}, {done_json_remote!r}):
    if os.path.exists(old):
        os.remove(old)
import torch, transformers
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'
vram = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1) if torch.cuda.is_available() else 0.0
print('[remote] ready torch:', torch.__version__, 'gpu:', gpu, f'({{vram}} GB)',
      'bf16:', torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False,
      'transformers:', transformers.__version__, flush=True)
"""
        print("[colab] Bootstrapping VM, extracting corpus & staging autonomous runner...", flush=True)
        rc = _stream_colab_exec(
            colab_bin,
            session.session_name,
            bootstrap_code,
            log_file=log_file,
            idle_timeout=180.0,
            wall_timeout_s=480.0,
            max_retries=3,
        )
        if rc != 0:
            raise RuntimeError(f"Bootstrap failed (exit {rc})")

        _set_status(
            "TRAINING_BUSY_KERNEL",
            session_name=session.session_name,
            gpu=session.assigned_gpu,
            gpu_hardware_name=session.gpu_hardware_name,
            max_steps=eff_max_steps,
            eval_every=eff_eval_every,
            browser_url=session.browser_url,
            hf_repo_id=hf_repo_id,
            balance_before=bal_before,
        )

        # Execute run_autonomous.py DIRECTLY inside the Colab Jupyter kernel (--timeout 0)
        # so the kernel stays BUSY continuously (Colab keeps busy kernels alive even if
        # this client VM suspends between chat messages).
        print(
            f"[colab] Submitting busy-kernel autonomous pipeline on `{session.session_name}` "
            f"(max_steps={eff_max_steps}, eval_every={eff_eval_every}, grace={args.grace_minutes}m)...",
            flush=True,
        )
        log_file.parent.mkdir(parents=True, exist_ok=True)
        exec_log_fp = log_file.open("a", encoding="utf-8")
        exec_proc = subprocess.Popen(
            [colab_bin, "exec", "-s", session.session_name, "--timeout", "0"],
            stdin=subprocess.PIPE,
            stdout=exec_log_fp,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        assert exec_proc.stdin is not None
        exec_proc.stdin.write(f"exec(open({runner_script_remote!r}).read())\n")
        exec_proc.stdin.close()
        exec_log_fp.close()
        launched_autonomous = True

        # Stream remote log via HTTP Contents API so we never depend on the WebSocket surviving
        local_remote_log = Path("logs") / f"remote_{args.run_name}.log"
        printed_len = 0
        started_step1 = False
        while True:
            time.sleep(15)
            if _download_http(colab_bin, session.session_name, remote_log, local_remote_log, timeout_s=45):
                txt = local_remote_log.read_text(encoding="utf-8", errors="replace")
                if len(txt) > printed_len:
                    sys.stdout.write(txt[printed_len:])
                    sys.stdout.flush()
                    printed_len = len(txt)
                if "[step 1/" in txt:
                    started_step1 = True
                if "[autonomous ERROR]" in txt:
                    raise RuntimeError("Autonomous remote runner reported an error (see remote log).")

            if args.launch_only and started_step1:
                print(
                    f"[colab] Confirmed busy-kernel training running at step 1 on `{session.session_name}`! "
                    "Leaving Colab kernel active; run with `--collect` to check progress or collect.",
                    flush=True,
                )
                return

            done_tmp = local_out_dir / "REMOTE_DONE.json"
            if _download_http(colab_bin, session.session_name, done_json_remote, done_tmp, timeout_s=45):
                res = collect_session(
                    colab_bin,
                    session_name=args.session_name,
                    run_name=args.run_name,
                    stop_when_done=not args.keep_session,
                )
                print("[colab] Collection complete:", json.dumps(res, indent=2), flush=True)
                try:
                    exec_proc.terminate()
                except Exception:
                    pass
                return

            if not check_session_exists(colab_bin, session.session_name):
                raise RuntimeError(f"Colab session `{session.session_name}` disappeared before REMOTE_DONE.json")
    except Exception as exc:
        _set_status(
            "FAILED",
            gpu=session.assigned_gpu,
            gpu_hardware_name=session.gpu_hardware_name,
            error=f"{type(exc).__name__}: {exc}",
        )
        if not args.keep_session and not args.launch_only:
            stop_session(colab_bin, session.session_name)
        raise
    finally:
        if not args.launch_only and not launched_autonomous and not args.keep_session:
            stop_session(colab_bin, session.session_name)


if __name__ == "__main__":
    main()
