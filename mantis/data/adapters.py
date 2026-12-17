"""Verified dataset adapters for public GUI grounding benchmarks & training corpora.

Each adapter matches the live Hugging Face schema verified in Phase 3 & Phase 6B:
- agentsea/wave-ui(-25k):      bbox=[x1, y1, x2, y2] px; rich intent in name/purpose/description/OCR
- moondream/seeclick:          271k 1920x1080 real web pages; elements=[{instruction, bbox, data_type}]
- showlab/ShowUI-desktop:      7.5k 3360x2100 native macOS desktop pairs (4 instruction styles)
- OS-Copilot/OS-Atlas-data:    bbox=[x1, y1, x2, y2] ALREADY normalized [0, 1]; macOS/Linux/Windows JSON+zip
- OS-Copilot/ScreenSpot-v2:    bbox=[x, y, w, h] px; desktop/web/mobile JSON + screenspotv2_image.zip
- TIGER-Lab/ScreenSpot-Pro:    bbox="[x1, y1, x2, y2]" JSON string px; img_size="[W, H]"; Parquet
"""

from __future__ import annotations

import ast
import json
import random
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator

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
from mantis.data.zoom_crop import ZoomCropConfig, generate_zoom_crop_sample

if TYPE_CHECKING:
    from mantis.data.firewall import LeakageFirewall

# Raw sources inside WaveUI that overlap held-out ScreenSpot eval benchmarks
_DEFAULT_WAVE_UI_EXCLUDED_SOURCES: frozenset[str] = frozenset(
    {"screenspot", "screenspot_v2", "screenspot_pro"}
)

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

# Interactive macOS AX + Linux AT-SPI roles we prefer from OS-Atlas (skip noisy giant text walls)
OS_ATLAS_INTERACTIVE_ROLES = {
    # macOS Accessibility roles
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
    # Linux AT-SPI / GTK / Qt interactive roles (VS Code, GIMP, LibreOffice, Firefox, Settings)
    "push-button",
    "toggle-button",
    "check-box",
    "radio-button",
    "menu-item",
    "check-menu-item",
    "radio-menu-item",
    "menu",
    "page-tab",
    "entry",
    "text",
    "combo-box",
    "link",
    "icon",
    "button",
    "list-item",
    "tree-item",
    "table-cell",
    "spin-button",
    "slider",
    "tool-bar",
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


def _extract_wave_ui_instruction(
    row: dict[str, Any],
    *,
    el_type: str,
    sample_index: int,
    vary_fields: bool = True,
) -> tuple[str, str] | None:
    """Select clean natural instruction + raw_label from WaveUI's rich metadata columns."""
    purpose = str(row.get("purpose") or "").strip()
    name = str(row.get("name") or "").strip()
    desc = str(row.get("description") or "").strip()
    ocr = str(row.get("OCR") or "").strip()
    raw_instr = str(row.get("instruction") or "").strip()

    # Clean sentinel strings like "None" / "null" that appear in agentsea/wave-ui
    def _clean_opt(val: str) -> str:
        return "" if val.lower() in ("none", "null", "n/a", "nan") else val

    purpose = _clean_opt(purpose)
    name = _clean_opt(name)
    desc = _clean_opt(desc)
    ocr = _clean_opt(ocr)
    raw_instr = _clean_opt(raw_instr)

    candidates: list[tuple[str, str, str]] = []
    if purpose and len(purpose) >= 4:
        candidates.append(("purpose", purpose, name or ocr or purpose))
    if name and not _is_generic_role_string(name):
        candidates.append(("name", name, name))
    if desc and not _is_generic_role_string(desc) and len(desc) <= 180:
        candidates.append(("description", desc, ocr or name or desc))
    if ocr and len(ocr) <= 100:
        candidates.append(("ocr", ocr, ocr))
    if raw_instr and not _is_generic_role_string(raw_instr):
        candidates.append(("raw", raw_instr, raw_instr))

    if not candidates:
        return None

    chosen_text, raw_label = candidates[0][1], candidates[0][2]
    if vary_fields and len(candidates) > 1:
        # Mix functional purpose (~45%), element name (~30%), visual description (~15%), and OCR (~10%)
        bucket = sample_index % 20
        by_kind = {k: (txt, lbl) for k, txt, lbl in candidates}
        if bucket < 9 and "purpose" in by_kind:
            chosen_text, raw_label = by_kind["purpose"]
        elif bucket < 15 and "name" in by_kind:
            chosen_text, raw_label = by_kind["name"]
        elif bucket < 18 and "description" in by_kind:
            chosen_text, raw_label = by_kind["description"]
        elif "ocr" in by_kind:
            chosen_text, raw_label = by_kind["ocr"]

    instruction = deterministic_paraphrase(
        chosen_text, element_type=el_type, seed_key=f"waveui_{sample_index}"
    )
    if not instruction:
        return None
    return instruction, raw_label


def _maybe_build_zoom_record(
    native_image: Image.Image,
    parent_record: GroundingRecord,
    *,
    rng: random.Random,
    zoom_crop_ratio: float,
    zoom_config: ZoomCropConfig | None = None,
    hygiene_config: HygieneConfig | None = None,
    image_store_dir: Path | None = None,
    image_path_base: Path | None = None,
) -> GroundingRecord | None:
    """Optionally emit a native-resolution 384x384 zoom crop for `parent_record`."""
    if zoom_crop_ratio <= 0.0 or rng.random() >= zoom_crop_ratio:
        return None
    sample = generate_zoom_crop_sample(
        native_image,
        parent_record,
        rng=rng,
        config=zoom_config,
        hygiene_config=hygiene_config,
    )
    if sample is None:
        return None
    crop_img, crop_rec = sample
    return finalize_record_with_image(
        crop_rec,
        crop_img,
        max_width=None,
        max_height=None,
        image_store_dir=image_store_dir,
        image_path_base=image_path_base,
    )


def parse_wave_ui_row(
    row: dict[str, Any],
    *,
    sample_index: int,
    split: str = "train",
    max_width: int | None = 640,
    max_height: int | None = 400,
    hygiene_config: HygieneConfig | None = None,
    exclude_sources: frozenset[str] | set[str] | None = _DEFAULT_WAVE_UI_EXCLUDED_SOURCES,
    vary_instruction_fields: bool = True,
    image_store_dir: Path | None = None,
    image_path_base: Path | None = None,
) -> GroundingRecord | None:
    """Convert one `agentsea/wave-ui(-25k)` row into a validated GroundingRecord."""
    raw_source = str(row.get("source") or "").strip().lower()
    if exclude_sources and raw_source in exclude_sources:
        return None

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
    extracted = _extract_wave_ui_instruction(
        row,
        el_type=el_type,
        sample_index=sample_index,
        vary_fields=vary_instruction_fields,
    )
    if extracted is None:
        return None
    instruction, raw_label = extracted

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
    return finalize_record_with_image(
        cleaned,
        image,
        max_width=max_width,
        max_height=max_height,
        image_store_dir=image_store_dir,
        image_path_base=image_path_base,
    )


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
    image_store_dir: Path | None = None,
    image_path_base: Path | None = None,
    zoom_crop_ratio: float = 0.0,
    zoom_config: ZoomCropConfig | None = None,
    firewall: LeakageFirewall | None = None,
    rng: random.Random | None = None,
) -> list[GroundingRecord]:
    """Parse one `OS-Copilot/OS-Atlas-data` screenshot entry (already normalized [0, 1] bboxes)."""
    img_filename = str(entry.get("img_filename", "unknown.png"))
    elements = list(entry.get("elements") or [])
    if rng is not None and len(elements) > max_elements_per_screen:
        rng.shuffle(elements)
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
    img_template = finalize_record_with_image(
        base_stub,
        image,
        max_width=max_width,
        max_height=max_height,
        image_store_dir=image_store_dir,
        image_path_base=image_path_base,
    )
    # Check parent screenshot against eval firewall BEFORE emitting full OR zoom-cropped views
    if firewall is not None and firewall.check_eval_leak(img_template) is not None:
        return []

    local_rng = rng or random.Random(42)
    full_count = 0
    for idx, el in enumerate(elements):
        if full_count >= max_elements_per_screen:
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
            image_path=img_template.image_path or img_filename,
            image_bytes=img_template.image_bytes,
        )
        cleaned, _ = validate_and_clean_record(rec, config=hygiene_config)
        if cleaned is not None:
            records.append(cleaned)
            full_count += 1
            zoom_rec = _maybe_build_zoom_record(
                image,
                cleaned,
                rng=local_rng,
                zoom_crop_ratio=zoom_crop_ratio,
                zoom_config=zoom_config,
                hygiene_config=hygiene_config,
                image_store_dir=image_store_dir,
                image_path_base=image_path_base,
            )
            if zoom_rec is not None:
                records.append(zoom_rec)

    return records


def parse_showui_desktop_row(
    row: dict[str, Any],
    *,
    sample_index: int,
    split: str = "train",
    max_width: int | None = 640,
    max_height: int | None = 400,
    hygiene_config: HygieneConfig | None = None,
    image_store_dir: Path | None = None,
    image_path_base: Path | None = None,
) -> tuple[GroundingRecord, Image.Image] | None:
    """Convert one `showlab/ShowUI-desktop` row (native 3360x2100 macOS desktop) to (record, native_img)."""
    image = row.get("image")
    if image is None:
        return None
    if not isinstance(image, Image.Image):
        image = decode_pil_image(image["bytes"] if isinstance(image, dict) else bytes(image))
    native_img = image.convert("RGB")

    bbox_raw = _parse_sequence_field(row["bbox"])
    if len(bbox_raw) != 4:
        return None
    x1, y1, x2, y2 = bbox_raw
    if max(abs(x1), abs(y1), abs(x2), abs(y2)) > 1.5:
        x1, y1, x2, y2 = xyxy_px_to_norm(x1, y1, x2, y2, native_img.width, native_img.height)

    raw_instr = str(row.get("instruction") or "").strip()
    if not raw_instr:
        return None
    style = str(row.get("type") or "original").strip().lower()
    # Original style uses snake_case like `message_ash`; appearance/spatial/situational are full sentences
    if style == "original":
        instruction = deterministic_paraphrase(
            raw_instr, element_type="other", seed_key=f"showui_dt_{sample_index}"
        )
    else:
        instruction = raw_instr

    pt_raw = row.get("point")
    if pt_raw:
        pts = _parse_sequence_field(pt_raw)
        point_norm = (pts[0], pts[1]) if len(pts) == 2 else ((x1 + x2) * 0.5, (y1 + y2) * 0.5)
    else:
        point_norm = ((x1 + x2) * 0.5, (y1 + y2) * 0.5)

    img_url = str(row.get("image_url") or "")
    app_hint = Path(img_url).parent.name.lower() if "/" in img_url else "macos"
    rec = GroundingRecord(
        sample_id=f"showui_dt_{sample_index:07d}",
        source="showui_desktop",
        split=split,
        width=native_img.width,
        height=native_img.height,
        instruction=instruction,
        raw_label=raw_instr,
        bbox_norm=(x1, y1, x2, y2),
        point_norm=point_norm,
        element_type="other",
        app_or_domain=f"desktop_{app_hint}",
        tags=("desktop", "macos", style),
        image_path=img_url,
    )
    cleaned, _ = validate_and_clean_record(rec, config=hygiene_config)
    if cleaned is None:
        return None
    finalized = finalize_record_with_image(
        cleaned,
        native_img,
        max_width=max_width,
        max_height=max_height,
        image_store_dir=image_store_dir,
        image_path_base=image_path_base,
    )
    return finalized, native_img


def parse_seeclick_screen_row(
    row: dict[str, Any],
    *,
    screen_index: int,
    split: str = "train",
    max_elements_per_screen: int = 6,
    max_width: int | None = 640,
    max_height: int | None = 400,
    hygiene_config: HygieneConfig | None = None,
    image_store_dir: Path | None = None,
    image_path_base: Path | None = None,
    zoom_crop_ratio: float = 0.0,
    zoom_config: ZoomCropConfig | None = None,
    firewall: LeakageFirewall | None = None,
    rng: random.Random | None = None,
) -> list[GroundingRecord]:
    """Parse one `moondream/seeclick` 1920x1080 real web screenshot with multiple elements.

    Prioritizes `hover`/icon elements (aria tooltips on icons & buttons) alongside
    diverse text controls so Mantis improves strongly on both web icons and web text.
    """
    image = row.get("image")
    if image is None:
        return []
    if not isinstance(image, Image.Image):
        image = decode_pil_image(image["bytes"] if isinstance(image, dict) else bytes(image))
    native_img = image.convert("RGB")

    elements_raw = row.get("elements") or []
    if isinstance(elements_raw, str):
        try:
            elements_raw = json.loads(elements_raw)
        except Exception:
            return []
    if not elements_raw:
        return []

    local_rng = rng or random.Random(42 + screen_index)
    # Prioritize icon/hover tooltips first, then shuffled text links/buttons
    hover_els = [e for e in elements_raw if isinstance(e, dict) and str(e.get("data_type", "")).lower() in ("hover", "icon")]
    other_els = [e for e in elements_raw if isinstance(e, dict) and e not in hover_els]
    local_rng.shuffle(hover_els)
    local_rng.shuffle(other_els)
    ordered = hover_els[: max(2, max_elements_per_screen // 2)] + other_els

    base_stub = GroundingRecord(
        sample_id="stub",
        source="seeclick_web",
        split=split,
        width=native_img.width,
        height=native_img.height,
        instruction="stub",
        raw_label="stub",
        bbox_norm=(0.0, 0.0, 1.0, 1.0),
        point_norm=(0.5, 0.5),
    )
    img_template = finalize_record_with_image(
        base_stub,
        native_img,
        max_width=max_width,
        max_height=max_height,
        image_store_dir=image_store_dir,
        image_path_base=image_path_base,
    )
    if firewall is not None and firewall.check_eval_leak(img_template) is not None:
        return []

    records: list[GroundingRecord] = []
    full_count = 0
    seen_labels: set[str] = set()
    for idx, el in enumerate(ordered):
        if full_count >= max_elements_per_screen:
            break
        raw_label = str(el.get("instruction") or "").strip()
        if not raw_label or len(raw_label) < 2 or len(raw_label) > 120:
            continue
        low_lbl = raw_label.lower()
        if low_lbl in seen_labels:
            continue
        seen_labels.add(low_lbl)

        bbox_vals = _parse_sequence_field(el["bbox"])
        if len(bbox_vals) != 4:
            continue
        x1, y1, x2, y2 = bbox_vals
        if max(abs(x1), abs(y1), abs(x2), abs(y2)) > 1.5:
            x1, y1, x2, y2 = xyxy_px_to_norm(x1, y1, x2, y2, native_img.width, native_img.height)

        raw_dt = str(el.get("data_type") or "text").strip().lower()
        el_type = "icon" if raw_dt in ("hover", "icon") else _normalize_element_type(raw_dt)
        sid = f"seeclick_{screen_index:07d}_{idx:03d}"
        # Keep ~50% concise labels (matching ScreenSpot-v2 style) and ~50% imperative commands
        if (screen_index + idx) % 2 == 0:
            instruction = deterministic_paraphrase(raw_label, element_type=el_type, seed_key=sid)
        else:
            instruction = raw_label

        rec = GroundingRecord(
            sample_id=sid,
            source="seeclick_web",
            split=split,
            width=img_template.width,
            height=img_template.height,
            instruction=instruction,
            raw_label=raw_label,
            bbox_norm=(x1, y1, x2, y2),
            point_norm=((x1 + x2) * 0.5, (y1 + y2) * 0.5),
            element_type=el_type,
            app_or_domain="web_seeclick",
            tags=("web", raw_dt),
            image_sha256=img_template.image_sha256,
            image_dhash=img_template.image_dhash,
            image_path=img_template.image_path,
            image_bytes=img_template.image_bytes,
        )
        cleaned, _ = validate_and_clean_record(rec, config=hygiene_config)
        if cleaned is not None:
            records.append(cleaned)
            full_count += 1
            zoom_rec = _maybe_build_zoom_record(
                native_img,
                cleaned,
                rng=local_rng,
                zoom_crop_ratio=zoom_crop_ratio,
                zoom_config=zoom_config,
                hygiene_config=hygiene_config,
                image_store_dir=image_store_dir,
                image_path_base=image_path_base,
            )
            if zoom_rec is not None:
                records.append(zoom_rec)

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


def _iter_hf_parquet_rows_fast(
    repo_id: str,
    *,
    split: str = "train",
    max_shards: int | None = None,
    batch_size: int = 128,
    download_batch_shards: int = 8,
) -> Iterator[dict[str, Any]]:
    """Download HF Parquet shards in parallel batches to local SSD and yield rows ~10x faster than streaming."""
    from concurrent.futures import ThreadPoolExecutor

    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    all_files = api.list_repo_files(repo_id, repo_type="dataset")
    prefix = f"data/{split}-"
    shards = sorted(f for f in all_files if f.startswith(prefix) and f.endswith(".parquet"))
    if not shards:
        # Fallback to HF streaming if repo layout does not match standard data/<split>-*.parquet
        from datasets import load_dataset

        yield from load_dataset(repo_id, split=split, streaming=True)
        return

    if max_shards is not None and max_shards > 0:
        shards = shards[:max_shards]

    def _dl(fname: str) -> str:
        return hf_hub_download(repo_id, fname, repo_type="dataset")

    for start in range(0, len(shards), download_batch_shards):
        chunk = shards[start : start + download_batch_shards]
        with ThreadPoolExecutor(max_workers=min(6, len(chunk))) as pool:
            local_paths = list(pool.map(_dl, chunk))
        for lp in local_paths:
            pf = pq.ParquetFile(lp)
            for batch in pf.iter_batches(batch_size=batch_size):
                for row in batch.to_pylist():
                    yield row


def stream_wave_ui_records(
    *,
    limit: int = 100,
    dataset_id: str = "agentsea/wave-ui-25k",
    splits: tuple[str, ...] = ("train",),
    max_width: int | None = 640,
    max_height: int | None = 400,
    platforms: set[str] | None = None,
    zoom_crop_ratio: float = 0.0,
    zoom_config: ZoomCropConfig | None = None,
    image_store_dir: Path | None = None,
    image_path_base: Path | None = None,
    firewall: LeakageFirewall | None = None,
    seed: int = 42,
) -> Iterator[GroundingRecord]:
    """Stream clean records from `agentsea/wave-ui` or `agentsea/wave-ui-25k` with optional zoom crops."""
    rng = random.Random(seed)
    yielded = 0
    global_idx = 0
    for split_name in splits:
        if yielded >= limit:
            break
        ds = _iter_hf_parquet_rows_fast(dataset_id, split=split_name)
        for row in ds:
            if yielded >= limit:
                break
            idx = global_idx
            global_idx += 1
            if platforms is not None:
                plat = str(row.get("platform") or "").strip().lower()
                if plat not in platforms:
                    continue
            try:
                raw_img = row.get("image")
                if raw_img is None:
                    continue
                native_img = (
                    raw_img.convert("RGB")
                    if isinstance(raw_img, Image.Image)
                    else decode_pil_image(raw_img["bytes"] if isinstance(raw_img, dict) else bytes(raw_img))
                )
                row_with_pil = dict(row)
                row_with_pil["image"] = native_img
                rec = parse_wave_ui_row(
                    row_with_pil,
                    sample_index=idx,
                    max_width=max_width,
                    max_height=max_height,
                    image_store_dir=image_store_dir,
                    image_path_base=image_path_base,
                )
            except Exception:
                continue
            if rec is None:
                continue
            if firewall is not None and firewall.check_eval_leak(rec) is not None:
                continue
            yield rec
            yielded += 1
            if yielded % 5000 == 0:
                print(f"  [wave-ui] streamed {yielded}/{limit} records (seen={global_idx})...", flush=True)
            if yielded < limit and zoom_crop_ratio > 0.0:
                zoom_rec = _maybe_build_zoom_record(
                    native_img,
                    rec,
                    rng=rng,
                    zoom_crop_ratio=zoom_crop_ratio,
                    zoom_config=zoom_config,
                    image_store_dir=image_store_dir,
                    image_path_base=image_path_base,
                )
                if zoom_rec is not None:
                    yield zoom_rec
                    yielded += 1
                    if yielded % 5000 == 0:
                        print(f"  [wave-ui] streamed {yielded}/{limit} records (seen={global_idx})...", flush=True)


def stream_showui_desktop_records(
    *,
    limit: int = 10000,
    max_width: int | None = 640,
    max_height: int | None = 400,
    zoom_crop_ratio: float = 0.0,
    zoom_config: ZoomCropConfig | None = None,
    image_store_dir: Path | None = None,
    image_path_base: Path | None = None,
    firewall: LeakageFirewall | None = None,
    seed: int = 42,
) -> Iterator[GroundingRecord]:
    """Stream native Retina macOS desktop records from `showlab/ShowUI-desktop`."""
    rng = random.Random(seed)
    ds = _iter_hf_parquet_rows_fast("showlab/ShowUI-desktop", split="train")
    yielded = 0
    for idx, row in enumerate(ds):
        if yielded >= limit:
            break
        try:
            parsed = parse_showui_desktop_row(
                row,
                sample_index=idx,
                max_width=max_width,
                max_height=max_height,
                image_store_dir=image_store_dir,
                image_path_base=image_path_base,
            )
        except Exception:
            continue
        if parsed is None:
            continue
        rec, native_img = parsed
        if firewall is not None and firewall.check_eval_leak(rec) is not None:
            continue
        yield rec
        yielded += 1
        if yielded % 2500 == 0:
            print(f"  [showui-desktop] streamed {yielded}/{limit} records...", flush=True)
        if yielded < limit and zoom_crop_ratio > 0.0:
            zoom_rec = _maybe_build_zoom_record(
                native_img,
                rec,
                rng=rng,
                zoom_crop_ratio=zoom_crop_ratio,
                zoom_config=zoom_config,
                image_store_dir=image_store_dir,
                image_path_base=image_path_base,
            )
            if zoom_rec is not None:
                yield zoom_rec
                yielded += 1
                if yielded % 2500 == 0:
                    print(f"  [showui-desktop] streamed {yielded}/{limit} records...", flush=True)


def stream_seeclick_records(
    *,
    limit: int = 40000,
    max_elements_per_screen: int = 6,
    max_width: int | None = 640,
    max_height: int | None = 400,
    zoom_crop_ratio: float = 0.0,
    zoom_config: ZoomCropConfig | None = None,
    image_store_dir: Path | None = None,
    image_path_base: Path | None = None,
    firewall: LeakageFirewall | None = None,
    seed: int = 42,
) -> Iterator[GroundingRecord]:
    """Stream real 1920x1080 web grounding records from `moondream/seeclick`."""
    rng = random.Random(seed)
    # Each shard has ~1,060 screens (~5,000-7,000 clean pairs); download only needed shards in parallel
    est_shards = max(4, (limit // 3500) + 4)
    ds = _iter_hf_parquet_rows_fast(
        "moondream/seeclick",
        split="train",
        max_shards=est_shards,
        download_batch_shards=6,
    )
    yielded = 0
    for screen_idx, row in enumerate(ds):
        if yielded >= limit:
            break
        try:
            recs = parse_seeclick_screen_row(
                row,
                screen_index=screen_idx,
                max_elements_per_screen=max_elements_per_screen,
                max_width=max_width,
                max_height=max_height,
                image_store_dir=image_store_dir,
                image_path_base=image_path_base,
                zoom_crop_ratio=zoom_crop_ratio,
                zoom_config=zoom_config,
                firewall=firewall,
                rng=rng,
            )
        except Exception:
            continue
        for rec in recs:
            yield rec
            yielded += 1
            if yielded % 5000 == 0:
                print(f"  [seeclick] streamed {yielded}/{limit} records (screens={screen_idx + 1})...", flush=True)
            if yielded >= limit:
                break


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
