"""Layer 1.75 — Native Apple Vision OCR bridge (`Vision.framework` via PyObjC).

Sits cleanly between Layer 1.5 macOS Accessibility grounding and Layer 2 Mantis v3 MLX
visual grounding:
- Loads Apple's built-in `/System/Library/Frameworks/Vision.framework` dynamically via
  `NSBundle` (zero extra pip packages) and runs `VNRecognizeTextRequest` directly on an
  in-memory Quartz `CGImage` (~7–15 ms warm on M4 Air).
- Only matches unambiguous on-screen text targets; automatically defers icons, spatial
  descriptions, input-field labels, ordinals, and duplicate/ambiguous text labels straight
  to Mantis v3's visual pointer.
- All text matching, filtering, and coordinate normalization functions are pure Python
  so they are 100% unit-testable in headless CI.
"""

from __future__ import annotations

import math
import re
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Sequence

from PIL import Image

from mantis.mlx.runtime import FrameSignature, compute_frame_signature, frame_diff_ratio

_TOKEN_RE = re.compile(r"[a-z0-9]+")

_LEADING_VERB_RE = re.compile(
    r"^(?:please\s+|can\s+you\s+|could\s+you\s+)?"
    r"(?:click|tap|press|select|open|hit|choose|go\s+to|switch\s+to)\s+(?:on\s+)?(?:the\s+)?",
    re.IGNORECASE,
)

_TRAILING_UI_NOUN_RE = re.compile(
    r"\s+(?:button|link|tab|item|option|label|text|menu\s+item)$",
    re.IGNORECASE,
)

# Queries that describe icons, shapes, colors, inputs, ordinals, or relative positions
# should go straight to Mantis v3 visual grounding rather than OCR.
_NON_OCR_QUERY_RE = re.compile(
    r"\b("
    r"icon|logo|avatar|glyph|symbol|badge|emoji|"
    r"gear|cog|magnifying\s+glass|hamburger|three\s+dots|ellipsis|chevron|arrow|caret|"
    r"cross|x\s+button|close\s+x|checkmark|star\s+icon|heart\s+icon|bell|trash\s+can|"
    r"circle|square|dot|thumbnail|picture|photo|image|illustration|diagram|"
    r"checkbox|toggle|switch|slider|radio\s+button|dropdown|input|text\s+field|text\s+box|search\s+bar|search\s+box|"
    r"first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th|last|"
    r"top\s+left|top\s+right|bottom\s+left|bottom\s+right|next\s+to|below|above|beside|under|left\s+of|right\s+of"
    r")\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class OCRTextBox:
    """One recognized text box in top-left normalized `[0, 1]` image coordinates."""

    text: str
    confidence: float
    bbox_norm: tuple[float, float, float, float]  # (x1, y1, x2, y2) top-left origin

    @property
    def center_norm(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox_norm
        return (round((x1 + x2) * 0.5, 5), round((y1 + y2) * 0.5, 5))

    @property
    def width_norm(self) -> float:
        return max(0.0, self.bbox_norm[2] - self.bbox_norm[0])

    @property
    def height_norm(self) -> float:
        return max(0.0, self.bbox_norm[3] - self.bbox_norm[1])


@dataclass(frozen=True)
class OCRMatchResult:
    """Matched on-screen text target from native Apple Vision OCR."""

    box: OCRTextBox
    x_norm: float
    y_norm: float
    confidence: float
    strategy: str  # "exact" | "tight_substring" | "token_match"
    elapsed_ms: float = 0.0
    ambiguous: bool = False
    candidates: tuple[OCRTextBox, ...] = ()


def vision_rect_to_top_left_norm(
    origin_x: float,
    origin_y: float,
    width: float,
    height: float,
) -> tuple[float, float, float, float]:
    """Convert Apple Vision bottom-left normalized rect to top-left `(x1, y1, x2, y2)`."""
    x1 = min(max(float(origin_x), 0.0), 1.0)
    x2 = min(max(float(origin_x + width), 0.0), 1.0)
    y1 = min(max(1.0 - float(origin_y + height), 0.0), 1.0)
    y2 = min(max(1.0 - float(origin_y), 0.0), 1.0)
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return (round(x1, 5), round(y1, 5), round(x2, 5), round(y2, 5))


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def is_visual_or_non_ocr_query(target: str) -> bool:
    """Return True when `target` is better handled by Mantis visual pointer than OCR."""
    raw = (target or "").strip()
    if not raw:
        return True
    # Quoted literal text explicitly asks for visible text even if it contains a keyword
    if (raw.startswith('"') and raw.endswith('"')) or (raw.startswith("'") and raw.endswith("'")):
        return False
    return bool(_NON_OCR_QUERY_RE.search(raw))


def clean_ocr_query(target: str) -> str:
    """Strip conversational verbs and generic UI nouns to isolate the expected on-screen label."""
    raw = (target or "").strip().rstrip(".!?;:")
    if not raw:
        return ""
    cleaned = _LEADING_VERB_RE.sub("", raw).strip()
    # Unwrap quotes if the user quoted a literal label
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ("'", '"'):
        return cleaned[1:-1].strip()
    cleaned = _TRAILING_UI_NOUN_RE.sub("", cleaned).strip()
    cleaned = re.sub(r"^the\s+", "", cleaned, flags=re.IGNORECASE).strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ("'", '"'):
        return cleaned[1:-1].strip()
    return cleaned


def match_ocr_text(
    boxes: Sequence[OCRTextBox],
    target: str,
    *,
    prefer_input: bool = False,
    min_score: float = 0.86,
    min_box_confidence: float = 0.25,
    ambiguity_margin: float = 0.08,
    min_separation_norm: float = 0.025,
) -> OCRMatchResult | None:
    """Resolve `target` against OCR text boxes with strict Skyfall-style precision.

    Returns `None` when OCR should defer to Mantis v3 (non-text/icon queries, inputs,
    or low-confidence misses). When `>= 2` spatially distinct text boxes match closely,
    returns `OCRMatchResult(..., ambiguous=True)` so the caller can let Mantis v3
    disambiguate visually rather than guessing blindly.
    """
    if prefer_input or not boxes or is_visual_or_non_ocr_query(target):
        return None

    query = clean_ocr_query(target)
    q_tokens = _tokenize(query)
    if not q_tokens:
        return None
    q_norm = " ".join(q_tokens)
    # Single 1-char labels (e.g. "x", "a") are too error-prone for OCR clicking
    if len(q_norm) < 2:
        return None

    scored: list[tuple[OCRTextBox, float, str]] = []
    q_set = set(q_tokens)

    for box in boxes:
        if box.confidence < min_box_confidence:
            continue
        c_tokens = _tokenize(box.text)
        if not c_tokens:
            continue
        c_norm = " ".join(c_tokens)
        c_set = set(c_tokens)

        score = 0.0
        strategy = ""
        if c_norm == q_norm:
            score = 0.96 + 0.03 * min(1.0, max(0.0, box.confidence))
            strategy = "exact"
        elif len(q_norm) >= 4 and q_norm in c_norm:
            ratio = len(q_norm) / max(len(c_norm), 1)
            if ratio >= 0.62:
                score = 0.85 + 0.11 * ratio
                strategy = "tight_substring"
        elif len(q_tokens) >= 2 and q_set.issubset(c_set):
            precision = len(q_set) / max(len(c_set), 1)
            if precision >= 0.70:
                score = 0.84 + 0.10 * precision
                strategy = "token_match"

        if score >= min_score:
            scored.append((box, score, strategy))

    if not scored:
        return None

    scored.sort(key=lambda item: (item[1], item[0].confidence), reverse=True)
    top_box, top_score, top_strategy = scored[0]

    # Detect spatially distinct ambiguous duplicates (e.g., two "Save" buttons on screen)
    distinct: list[OCRTextBox] = [top_box]
    for box, score, _ in scored[1:]:
        if (top_score - score) > ambiguity_margin:
            break
        cx, cy = box.center_norm
        if all(
            math.hypot(cx - prev.center_norm[0], cy - prev.center_norm[1]) >= min_separation_norm
            for prev in distinct
        ):
            distinct.append(box)
            if len(distinct) >= 5:
                break

    ambiguous = len(distinct) >= 2
    cx, cy = top_box.center_norm
    return OCRMatchResult(
        box=top_box,
        x_norm=cx,
        y_norm=cy,
        confidence=round(min(0.99, top_score), 3),
        strategy=top_strategy,
        ambiguous=ambiguous,
        candidates=tuple(distinct),
    )


class OCRFrameCache:
    """Tiny fuzzy LRU cache of extracted Vision OCR boxes for mostly static screens."""

    def __init__(
        self,
        maxsize: int = 2,
        *,
        max_diff_fraction: float = 0.005,
        pixel_delta_threshold: int = 12,
    ) -> None:
        self.maxsize = max(0, int(maxsize))
        self.max_diff_fraction = float(max_diff_fraction)
        self.pixel_delta_threshold = int(pixel_delta_threshold)
        self._store: OrderedDict[int, tuple[FrameSignature, list[OCRTextBox]]] = OrderedDict()
        self._seq = 0

    def get(self, sig: FrameSignature) -> list[OCRTextBox] | None:
        if self.maxsize <= 0 or not self._store:
            return None
        for key in reversed(list(self._store.keys())):
            stored_sig, boxes = self._store[key]
            diff = frame_diff_ratio(
                sig, stored_sig, pixel_delta_threshold=self.pixel_delta_threshold
            )
            if diff <= self.max_diff_fraction:
                self._store.move_to_end(key)
                return boxes
        return None

    def put(self, sig: FrameSignature, boxes: list[OCRTextBox]) -> None:
        if self.maxsize <= 0:
            return
        self._seq += 1
        self._store[self._seq] = (sig, boxes)
        self._store.move_to_end(self._seq)
        while len(self._store) > self.maxsize:
            self._store.popitem(last=False)

    def clear(self) -> None:
        self._store.clear()


# ---------------------------------------------------------------------------
# Native macOS Vision.framework OCR execution (zero extra pip dependencies)
# ---------------------------------------------------------------------------

_VISION_LOADED: bool | None = None
_VISION_CLASSES: tuple[Any, Any] | None = None
_DEFAULT_OCR_CACHE = OCRFrameCache(maxsize=2)


def _load_vision_classes() -> tuple[Any, Any] | None:
    """Dynamically load Apple's built-in Vision.framework via Foundation.NSBundle."""
    global _VISION_LOADED, _VISION_CLASSES
    if _VISION_LOADED is not None:
        return _VISION_CLASSES
    try:
        import Foundation  # type: ignore[import-not-found]
        import objc  # type: ignore[import-not-found]

        bundle = Foundation.NSBundle.bundleWithPath_("/System/Library/Frameworks/Vision.framework")
        if bundle is None or not bundle.load():
            _VISION_LOADED = False
            _VISION_CLASSES = None
            return None
        handler_cls = objc.lookUpClass("VNImageRequestHandler")
        request_cls = objc.lookUpClass("VNRecognizeTextRequest")
        _VISION_LOADED = True
        _VISION_CLASSES = (handler_cls, request_cls)
        return _VISION_CLASSES
    except Exception:
        _VISION_LOADED = False
        _VISION_CLASSES = None
        return None


def _pil_to_cgimage(image: Image.Image) -> Any | None:
    """Convert a PIL image directly to an in-memory Quartz CGImageRef (zero disk I/O)."""
    import Quartz  # type: ignore[import-not-found]

    rgba = image if image.mode == "RGBA" else image.convert("RGBA")
    w, h = rgba.size
    if w <= 0 or h <= 0:
        return None
    raw = rgba.tobytes()
    provider = Quartz.CGDataProviderCreateWithData(None, raw, len(raw), None)
    if provider is None:
        return None
    color_space = Quartz.CGColorSpaceCreateDeviceRGB()
    bitmap_info = int(Quartz.kCGBitmapByteOrderDefault) | int(Quartz.kCGImageAlphaLast)
    return Quartz.CGImageCreate(
        w,
        h,
        8,
        32,
        w * 4,
        color_space,
        bitmap_info,
        provider,
        None,
        False,
        Quartz.kCGRenderingIntentDefault,
    )


def extract_ocr_text_boxes(
    image: Image.Image,
    *,
    accurate: bool = False,
    max_width: int = 1440,
    min_confidence: float = 0.25,
    cache: OCRFrameCache | None = _DEFAULT_OCR_CACHE,
) -> tuple[list[OCRTextBox], float]:
    """Run native macOS Vision OCR on `image` and return `(boxes, elapsed_ms)`."""
    t0 = time.perf_counter()
    classes = _load_vision_classes()
    if classes is None:
        return [], 0.0

    rgb = image if image.mode == "RGB" else image.convert("RGB")
    if rgb.width > max_width and max_width > 0:
        scale = max_width / float(rgb.width)
        work_img = rgb.resize(
            (max_width, max(1, int(round(rgb.height * scale)))),
            Image.Resampling.BILINEAR,
        )
    else:
        work_img = rgb

    sig: FrameSignature | None = None
    if cache is not None:
        sig = compute_frame_signature(work_img, menu_bar_mask_fraction=0.045)
        cached = cache.get(sig)
        if cached is not None:
            return cached, round((time.perf_counter() - t0) * 1000.0, 2)

    try:
        handler_cls, request_cls = classes
        cg_img = _pil_to_cgimage(work_img)
        if cg_img is None:
            return [], round((time.perf_counter() - t0) * 1000.0, 2)

        req = request_cls.alloc().init()
        # VNRequestTextRecognitionLevel: 0 = Accurate, 1 = Fast (~7-15 ms on M4 Air)
        req.setRecognitionLevel_(0 if accurate else 1)
        req.setUsesLanguageCorrection_(False)

        handler = handler_cls.alloc().initWithCGImage_options_(cg_img, {})
        ok = handler.performRequests_error_([req], None)
        if isinstance(ok, tuple):
            ok = bool(ok[0])
        if not ok:
            return [], round((time.perf_counter() - t0) * 1000.0, 2)

        boxes: list[OCRTextBox] = []
        for obs in req.results() or []:
            top = obs.topCandidates_(1)
            if not top:
                continue
            cand = top[0]
            conf = float(cand.confidence())
            if conf < min_confidence:
                continue
            text = str(cand.string() or "").strip()
            if not text:
                continue
            bb = obs.boundingBox()
            bbox_norm = vision_rect_to_top_left_norm(
                float(bb.origin.x),
                float(bb.origin.y),
                float(bb.size.width),
                float(bb.size.height),
            )
            boxes.append(OCRTextBox(text=text, confidence=round(conf, 4), bbox_norm=bbox_norm))

        if cache is not None and sig is not None:
            cache.put(sig, boxes)
        return boxes, round((time.perf_counter() - t0) * 1000.0, 2)
    except Exception:
        return [], round((time.perf_counter() - t0) * 1000.0, 2)


def format_ocr_boxes_for_qa(
    boxes: Sequence[OCRTextBox],
    *,
    max_lines: int = 36,
    max_chars: int = 1400,
    min_confidence: float = 0.25,
) -> list[str]:
    """Group Vision OCR boxes into clean top-to-bottom visible text lines for Screen Q&A.

    Merges adjacent boxes sitting on the same visual horizontal row so prices, labels,
    error banners, and table cells remain readable in `Visible text:` while staying well
    inside the router's context window.
    """
    valid: list[OCRTextBox] = []
    for box in boxes:
        if box.confidence < min_confidence:
            continue
        cleaned = re.sub(r"\s+", " ", (box.text or "").strip())
        if not cleaned:
            continue
        valid.append(OCRTextBox(text=cleaned, confidence=box.confidence, bbox_norm=box.bbox_norm))
    if not valid:
        return []

    # Sort top-to-bottom by vertical center, then left-to-right
    valid.sort(key=lambda b: (b.center_norm[1], b.bbox_norm[0]))

    rows: list[list[OCRTextBox]] = []
    for box in valid:
        cy = box.center_norm[1]
        placed = False
        if rows:
            prev_row = rows[-1]
            row_cy = sum(b.center_norm[1] for b in prev_row) / len(prev_row)
            row_h = max(0.012, min(b.height_norm for b in prev_row))
            tol = max(0.012, min(0.028, 0.60 * min(row_h, max(0.012, box.height_norm))))
            if abs(cy - row_cy) <= tol:
                prev_row.append(box)
                placed = True
        if not placed:
            rows.append([box])

    lines: list[str] = []
    seen_norm: set[str] = set()
    total_chars = 0

    for row in rows:
        row.sort(key=lambda b: b.bbox_norm[0])
        parts: list[str] = [row[0].text]
        prev = row[0]
        for cur in row[1:]:
            gap = cur.bbox_norm[0] - prev.bbox_norm[2]
            sep = " · " if gap > 0.08 else " "
            parts.append(sep + cur.text)
            prev = cur
        line = re.sub(r"\s+", " ", "".join(parts)).strip()
        if not line:
            continue
        norm_key = line.lower()
        if norm_key in seen_norm:
            continue
        seen_norm.add(norm_key)

        if len(line) > 120:
            line = line[:117].rstrip() + "..."
        if total_chars + len(line) > max_chars and lines:
            break
        lines.append(line)
        total_chars += len(line) + 3
        if len(lines) >= max_lines:
            break

    return lines


def extract_ocr_visible_text(
    image: Image.Image,
    *,
    accurate: bool = False,
    max_width: int = 1440,
    min_confidence: float = 0.25,
    max_lines: int = 36,
    max_chars: int = 1400,
    cache: OCRFrameCache | None = _DEFAULT_OCR_CACHE,
) -> tuple[list[str], float]:
    """Run native Apple Vision OCR (~8 ms) and return clean visible text lines for Screen Q&A."""
    t0 = time.perf_counter()
    boxes, _ = extract_ocr_text_boxes(
        image,
        accurate=accurate,
        max_width=max_width,
        min_confidence=min_confidence,
        cache=cache,
    )
    lines = format_ocr_boxes_for_qa(
        boxes,
        max_lines=max_lines,
        max_chars=max_chars,
        min_confidence=min_confidence,
    )
    return lines, round((time.perf_counter() - t0) * 1000.0, 2)


def resolve_ocr_target(
    image: Image.Image,
    target: str,
    *,
    prefer_input: bool = False,
    accurate: bool = False,
    min_score: float = 0.86,
    cache: OCRFrameCache | None = _DEFAULT_OCR_CACHE,
) -> OCRMatchResult | None:
    """One-call helper: skip non-OCR queries immediately, else run Vision OCR & match."""
    if prefer_input or is_visual_or_non_ocr_query(target):
        return None
    t0 = time.perf_counter()
    boxes, _ = extract_ocr_text_boxes(image, accurate=accurate, cache=cache)
    match = match_ocr_text(boxes, target, prefer_input=prefer_input, min_score=min_score)
    if match is None:
        return None
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return OCRMatchResult(
        box=match.box,
        x_norm=match.x_norm,
        y_norm=match.y_norm,
        confidence=match.confidence,
        strategy=match.strategy,
        elapsed_ms=elapsed_ms,
        ambiguous=match.ambiguous,
        candidates=match.candidates,
    )
