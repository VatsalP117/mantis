"""Verified dataset adapters for public GUI grounding benchmarks & training corpora.

Each adapter matches the live Hugging Face schema verified in Phase 3:
- agentsea/wave-ui-25k:        bbox=[x1, y1, x2, y2] px; rich intent in name/purpose/description/OCR
- OS-Copilot/OS-Atlas-data:    bbox=[x1, y1, x2, y2] ALREADY normalized [0, 1]; macOS/Linux/Windows JSON+zip
- OS-Copilot/ScreenSpot-v2:    bbox=[x, y, w, h] px; desktop/web/mobile JSON + screenspotv2_image.zip
- TIGER-Lab/ScreenSpot-Pro:    bbox="[x1, y1, x2, y2]" JSON string px; img_size="[W, H]"; Parquet
"""

from __future__ import annotations

import ast
import json
import zipfile
from pathlib import Path
from typing import Any, Iterator

from PIL import Image

from mantis.data.hygiene import (
    HygieneConfig,
    finalize_record_with_image,
    validate_and_clean_record,
    xywh_px_to_norm,
    xyxy_px_to_norm,
)
from mantis.data.paraphrase import deterministic_paraphrase
from mantis.data.schema import GroundingRecord, decode_pil_image

# Raw DOM role strings that WaveUI sometimes puts into its `instruction` column
_GENERIC_ROLE_TOKENS = {
    "statictext",
    "link",
    "button",
    "generic",
    "none",
    "image",
    "img",
    "div",
    "span",
    "textbox",
    "checkbox",
    "heading",
    "listitem",
    "menuitem",
    "tab",
}

# Interactive macOS AX roles we prefer from OS-Atlas (skip noisy giant AXStaticText walls by default)
OS_ATLAS_INTERACTIVE_ROLES = {
    "AXButton",
    "AXLink",
    "AXCheckBox",
    "AXRadioButton",
    "AXPopUpButton",
    "AXMenuButton",
    "AXMenuItem",
    "AXTextField",
    "AXSearchField",
    "AXTabButton",
    "AXTab",
    "AXSwitch",
    "AXDisclosureTriangle",
    "AXSlider",
    "AXComboBox",
    "AXImage",
    "AXToolbarButton",
}


def _normalize_element_type(raw_type: str | None) -> str:
    t = (raw_type or "").strip().lower()
    if not t:
        return "other"
    if "icon" in t or t in ("image", "aximage"):
        return "icon"
    if "check" in t or "switch" in t or "toggle" in t or "radio" in t:
        return "checkbox"
    if "drop" in t or "select" in t or "popup" in t or "combo" in t or "menu" in t:
        return "dropdown"
    if "input" in t or "text_field" in t or "textfield" in t or "search" in t or "edit" in t:
        return "input"
    if "button" in t or "btn" in t:
        return "button"
    if "cell" in t or "row" in t:
        return "cell"
    if "text" in t or "link" in t or "label" in t or "heading" in t:
        return "text"
    return "other"


def _parse_sequence_field(val: Any) -> list[float]:
    """Parse either a Python list/tuple or a stringified list like '[1774, 1586, 2113, 1618]'."""
    if isinstance(val, (list, tuple)):
        return [float(x) for x in val]
    if isinstance(val, str):
        parsed = ast.literal_eval(val.strip())
        if isinstance(parsed, (list, tuple)):
            return [float(x) for x in parsed]
    raise ValueError(f"Cannot parse coordinate list from {val!r}")


def _is_generic_role_string(text: str) -> bool:
    parts = [p.strip().lower() for p in text.replace("/", ",").split(",") if p.strip()]
    return bool(parts) and all(p in _GENERIC_ROLE_TOKENS for p in parts)


def parse_wave_ui_row(
    row: dict[str, Any],
    *,
    sample_index: int,
    split: str = "train",
    max_width: int | None = 640,
    max_height: int | None = 400,
    hygiene_config: HygieneConfig | None = None,
) -> GroundingRecord | None:
    """Convert one `agentsea/wave-ui-25k` row into a validated GroundingRecord."""
    image = row.get("image")
    if image is None:
        return None
    if not isinstance(image, Image.Image):
        image = decode_pil_image(image["bytes"] if isinstance(image, dict) else bytes(image))

    res = row.get("resolution")
    orig_w = int(res[0]) if res and len(res) >= 2 else image.width
    orig_h = int(res[1]) if res and len(res) >= 2 else image.height

    bbox_raw = _parse_sequence_field(row["bbox"])
    if len(bbox_raw) != 4:
        return None
    bbox_norm = xyxy_px_to_norm(bbox_raw[0], bbox_raw[1], bbox_raw[2], bbox_raw[3], orig_w, orig_h)
    point_norm = ((bbox_norm[0] + bbox_norm[2]) * 0.5, (bbox_norm[1] + bbox_norm[3]) * 0.5)

    el_type = _normalize_element_type(str(row.get("type") or ""))

    # WaveUI's `instruction` is often just a DOM role ('StaticText, link'); prefer rich fields
    purpose = str(row.get("purpose") or "").strip()
    name = str(row.get("name") or "").strip()
    desc = str(row.get("description") or "").strip()
    ocr = str(row.get("OCR") or "").strip()
    raw_instr = str(row.get("instruction") or "").strip()

    if purpose and len(purpose) >= 4:
        instruction = deterministic_paraphrase(purpose, element_type=el_type, seed_key=f"waveui_{sample_index}")
        raw_label = name or ocr or purpose
    elif name and not _is_generic_role_string(name):
        instruction = deterministic_paraphrase(name, element_type=el_type, seed_key=f"waveui_{sample_index}")
        raw_label = name
    elif desc and not _is_generic_role_string(desc):
        instruction = deterministic_paraphrase(desc, element_type=el_type, seed_key=f"waveui_{sample_index}")
        raw_label = ocr or desc
    elif ocr:
        instruction = deterministic_paraphrase(ocr, element_type=el_type, seed_key=f"waveui_{sample_index}")
        raw_label = ocr
    elif raw_instr and not _is_generic_role_string(raw_instr):
        instruction = deterministic_paraphrase(raw_instr, element_type=el_type, seed_key=f"waveui_{sample_index}")
        raw_label = raw_instr
    else:
        return None

    platform = str(row.get("platform") or row.get("source") or "web").strip().lower()
    rec = GroundingRecord(
        sample_id=f"waveui_{sample_index:07d}",
        source="wave_ui",
        split=split,
        width=orig_w,
        height=orig_h,
        instruction=instruction,
        raw_label=raw_label,
        bbox_norm=bbox_norm,
        point_norm=point_norm,
        element_type=el_type,
        app_or_domain=platform,
        tags=(platform,),
    )
    cleaned, _ = validate_and_clean_record(rec, config=hygiene_config)
    if cleaned is None:
        return None
    return finalize_record_with_image(cleaned, image, max_width=max_width, max_height=max_height)


def parse_os_atlas_screenshot_entry(
    entry: dict[str, Any],
    image: Image.Image,
    *,
    domain: str = "macos",
    split: str = "train",
    max_elements_per_screen: int = 8,
    interactive_only: bool = True,
    max_width: int | None = 640,
    max_height: int | None = 400,
    hygiene_config: HygieneConfig | None = None,
) -> list[GroundingRecord]:
    """Parse one `OS-Copilot/OS-Atlas-data` screenshot entry (already normalized [0, 1] bboxes)."""
    img_filename = str(entry.get("img_filename", "unknown.png"))
    elements = entry.get("elements") or []
    records: list[GroundingRecord] = []

    # Finalize resized image + hashes once and reuse across all elements on this screenshot
    base_stub = GroundingRecord(
        sample_id="stub",
        source="os_atlas",
        split=split,
        width=image.width,
        height=image.height,
        instruction="stub",
        raw_label="stub",
        bbox_norm=(0.0, 0.0, 1.0, 1.0),
        point_norm=(0.5, 0.5),
    )
    img_template = finalize_record_with_image(base_stub, image, max_width=max_width, max_height=max_height)

    for idx, el in enumerate(elements):
        if len(records) >= max_elements_per_screen:
            break
        raw_role = str(el.get("data_type") or "")
        if interactive_only and raw_role and raw_role not in OS_ATLAS_INTERACTIVE_ROLES:
            continue

        raw_label = str(el.get("instruction") or "").strip()
        if not raw_label or len(raw_label) > 120:
            continue

        bbox_vals = _parse_sequence_field(el["bbox"])
        if len(bbox_vals) != 4:
            continue
        # OS-Atlas desktop JSON stores [x1, y1, x2, y2] already normalized to [0, 1]
        x1, y1, x2, y2 = bbox_vals
        if max(abs(x1), abs(y1), abs(x2), abs(y2)) > 1.5:
            # Fallback if a non-desktop split stores pixel coordinates
            x1, y1, x2, y2 = xyxy_px_to_norm(x1, y1, x2, y2, image.width, image.height)

        el_type = _normalize_element_type(raw_role)
        sid = f"osatlas_{domain}_{Path(img_filename).stem}_{idx:03d}"
        instruction = deterministic_paraphrase(raw_label, element_type=el_type, seed_key=sid)

        rec = GroundingRecord(
            sample_id=sid,
            source="os_atlas",
            split=split,
            width=img_template.width,
            height=img_template.height,
            instruction=instruction,
            raw_label=raw_label,
            bbox_norm=(x1, y1, x2, y2),
            point_norm=((x1 + x2) * 0.5, (y1 + y2) * 0.5),
            element_type=el_type,
            app_or_domain=f"desktop_{domain}",
            tags=(domain, raw_role) if raw_role else (domain,),
            image_sha256=img_template.image_sha256,
            image_dhash=img_template.image_dhash,
            image_path=img_filename,
            image_bytes=img_template.image_bytes,
        )
        cleaned, _ = validate_and_clean_record(rec, config=hygiene_config)
        if cleaned is not None:
            records.append(cleaned)

    return records


def parse_screenspot_v2_entry(
    entry: dict[str, Any],
    image: Image.Image,
    *,
    domain: str,
    sample_index: int,
    max_width: int | None = None,
    max_height: int | None = None,
) -> GroundingRecord | None:
    """Parse one `OS-Copilot/ScreenSpot-v2` JSON entry (bbox is pixel [x, y, w, h])."""
    bbox_raw = _parse_sequence_field(entry["bbox"])
    if len(bbox_raw) != 4:
        return None
    bbox_norm = xywh_px_to_norm(
        bbox_raw[0], bbox_raw[1], bbox_raw[2], bbox_raw[3], image.width, image.height
    )
    el_type = _normalize_element_type(str(entry.get("data_type") or "text"))
    data_source = str(entry.get("data_source") or domain).strip().lower()
    instruction = str(entry.get("instruction") or "").strip()
    if not instruction:
        return None

    rec = GroundingRecord(
        sample_id=f"screenspot_v2_{domain}_{sample_index:04d}",
        source="screenspot_v2",
        split="eval_screenspot_v2",
        width=image.width,
        height=image.height,
        instruction=instruction,
        raw_label=instruction,
        bbox_norm=bbox_norm,
        point_norm=((bbox_norm[0] + bbox_norm[2]) * 0.5, (bbox_norm[1] + bbox_norm[3]) * 0.5),
        element_type=el_type,
        app_or_domain=f"{domain}_{data_source}",
        tags=(domain, data_source, el_type),
        image_path=str(entry.get("img_filename", "")),
    )
    cleaned, _ = validate_and_clean_record(rec, config=HygieneConfig(scrub_pii=False))
    if cleaned is None:
        return None
    return finalize_record_with_image(cleaned, image, max_width=max_width, max_height=max_height)


def parse_screenspot_pro_row(
    row: dict[str, Any],
    *,
    sample_index: int,
    max_width: int | None = None,
    max_height: int | None = None,
) -> GroundingRecord | None:
    """Parse one `TIGER-Lab/ScreenSpot-Pro` row (stringified pixel [x1, y1, x2, y2])."""
    image = row.get("image")
    if image is None:
        return None
    if not isinstance(image, Image.Image):
        image = decode_pil_image(image["bytes"] if isinstance(image, dict) else bytes(image))

    img_size = _parse_sequence_field(row["img_size"]) if row.get("img_size") else [image.width, image.height]
    orig_w, orig_h = int(img_size[0]), int(img_size[1])
    bbox_raw = _parse_sequence_field(row["bbox"])
    if len(bbox_raw) != 4:
        return None
    bbox_norm = xyxy_px_to_norm(bbox_raw[0], bbox_raw[1], bbox_raw[2], bbox_raw[3], orig_w, orig_h)
    el_type = _normalize_element_type(str(row.get("ui_type") or "other"))
    platform = str(row.get("platform") or "desktop").strip().lower()
    app = str(row.get("application") or "unknown").strip().lower()
    group = str(row.get("group") or "").strip().lower()
    instruction = str(row.get("instruction") or "").strip()
    if not instruction:
        return None

    tags = tuple(t for t in (platform, group, el_type) if t)
    rec = GroundingRecord(
        sample_id=str(row.get("id") or f"screenspot_pro_{sample_index:04d}"),
        source="screenspot_pro",
        split="eval_screenspot_pro",
        width=orig_w,
        height=orig_h,
        instruction=instruction,
        raw_label=instruction,
        bbox_norm=bbox_norm,
        point_norm=((bbox_norm[0] + bbox_norm[2]) * 0.5, (bbox_norm[1] + bbox_norm[3]) * 0.5),
        element_type=el_type,
        app_or_domain=f"{platform}_{app}",
        tags=tags,
        image_path=str(row.get("img_filename", "")),
    )
    cleaned, _ = validate_and_clean_record(rec, config=HygieneConfig(scrub_pii=False))
    if cleaned is None:
        return None
    return finalize_record_with_image(cleaned, image, max_width=max_width, max_height=max_height)


def stream_wave_ui_records(
    *,
    limit: int = 100,
    max_width: int | None = 640,
    max_height: int | None = 400,
    platforms: set[str] | None = None,
) -> Iterator[GroundingRecord]:
    """Stream clean records from `agentsea/wave-ui-25k` without downloading all 22 shards."""
    from datasets import load_dataset

    ds = load_dataset("agentsea/wave-ui-25k", split="train", streaming=True)
    yielded = 0
    for idx, row in enumerate(ds):
        if yielded >= limit:
            break
        if platforms is not None:
            plat = str(row.get("platform") or "").strip().lower()
            if plat not in platforms:
                continue
        rec = parse_wave_ui_row(row, sample_index=idx, max_width=max_width, max_height=max_height)
        if rec is not None:
            yield rec
            yielded += 1


def stream_screenspot_pro_records(
    *,
    split: str = "test",
    limit: int | None = None,
    platforms: set[str] | None = None,
    max_width: int | None = None,
    max_height: int | None = None,
) -> Iterator[GroundingRecord]:
    """Stream frozen eval records from `TIGER-Lab/ScreenSpot-Pro`."""
    from datasets import load_dataset

    ds = load_dataset("TIGER-Lab/ScreenSpot-Pro", split=split, streaming=True)
    yielded = 0
    for idx, row in enumerate(ds):
        if limit is not None and yielded >= limit:
            break
        if platforms is not None:
            plat = str(row.get("platform") or "").strip().lower()
            if plat not in platforms:
                continue
        rec = parse_screenspot_pro_row(
            row, sample_index=idx, max_width=max_width, max_height=max_height
        )
        if rec is not None:
            yield rec
            yielded += 1


def load_screenspot_v2_records(
    *,
    domains: tuple[str, ...] = ("desktop", "web"),
    limit_per_domain: int | None = None,
    max_width: int | None = None,
    max_height: int | None = None,
) -> list[GroundingRecord]:
    """Download & parse `OS-Copilot/ScreenSpot-v2` JSON annotations + zip images."""
    from huggingface_hub import hf_hub_download

    zip_path = hf_hub_download("OS-Copilot/ScreenSpot-v2", "screenspotv2_image.zip", repo_type="dataset")
    records: list[GroundingRecord] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        # Index zip members by basename for robust lookup regardless of leading folder
        by_name = {Path(m).name: m for m in zf.namelist() if not m.endswith("/")}
        for domain in domains:
            json_name = f"screenspot_{domain}_v2.json"
            json_path = hf_hub_download("OS-Copilot/ScreenSpot-v2", json_name, repo_type="dataset")
            entries = json.loads(Path(json_path).read_text(encoding="utf-8"))
            count = 0
            for idx, entry in enumerate(entries):
                if limit_per_domain is not None and count >= limit_per_domain:
                    break
                fname = Path(str(entry.get("img_filename", ""))).name
                member = by_name.get(fname)
                if member is None:
                    continue
                img = decode_pil_image(zf.read(member))
                rec = parse_screenspot_v2_entry(
                    entry, img, domain=domain, sample_index=idx, max_width=max_width, max_height=max_height
                )
                if rec is not None:
                    records.append(rec)
                    count += 1
    return records
