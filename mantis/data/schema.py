"""Canonical grounding data schema and Parquet/JSONL shard I/O for Mantis.

Every data source (OS-Atlas, WaveUI, native macOS AXUIElement, Playwright
synthetic UIs, ScreenSpot-v2, ScreenSpot-Pro, Everyday macOS 100) normalizes
into `GroundingRecord` with unified normalized [0, 1] (x1, y1, x2, y2) boxes.
"""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image


def compute_image_sha256(image_bytes: bytes) -> str:
    """Return hex SHA-256 of raw image bytes for exact deduplication."""
    return hashlib.sha256(image_bytes).hexdigest()


def compute_image_dhash(image: Image.Image, hash_size: int = 8) -> str:
    """Compute a 64-bit perceptual difference hash (dHash) as a 16-char hex string.

    Robust against resolution changes and PNG/JPEG recompression so our
    train/eval leakage firewall catches resized copies of held-out screenshots.
    """
    gray = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = diff.flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bool(bit))
    hex_len = (hash_size * hash_size + 3) // 4
    return f"{value:0{hex_len}x}"


def dhash_hamming_distance(hash_a: str, hash_b: str) -> int:
    """Return Hamming bit distance between two hex perceptual hashes."""
    return (int(hash_a, 16) ^ int(hash_b, 16)).bit_count()


def encode_pil_png(image: Image.Image) -> bytes:
    """Encode a PIL image to deterministic lossless RGB PNG bytes (fast compress_level=1)."""
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG", optimize=False, compress_level=1)
    return buf.getvalue()


def decode_pil_image(image_bytes: bytes) -> Image.Image:
    """Decode raw PNG/JPEG bytes to an RGB PIL Image."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        return img.convert("RGB")


@dataclass(frozen=True)
class GroundingRecord:
    """Unified Mantis grounding record across all training and evaluation sources."""

    sample_id: str
    source: str
    split: str
    width: int
    height: int
    instruction: str
    raw_label: str
    bbox_norm: tuple[float, float, float, float]  # (x1, y1, x2, y2) in [0, 1]
    point_norm: tuple[float, float]  # (cx, cy) in [0, 1]
    element_type: str = "other"  # text | icon | button | input | checkbox | dropdown | cell | other
    app_or_domain: str = "unknown"
    tags: tuple[str, ...] = field(default_factory=tuple)
    image_sha256: str = ""
    image_dhash: str = ""
    image_path: str = ""
    image_bytes: bytes | None = field(default=None, repr=False)

    def to_metadata_dict(self) -> dict[str, object]:
        """Serialize metadata (excluding raw image bytes) for JSONL manifests."""
        data = asdict(self)
        data.pop("image_bytes", None)
        data["bbox_norm"] = list(self.bbox_norm)
        data["point_norm"] = list(self.point_norm)
        data["tags"] = list(self.tags)
        return data

    @classmethod
    def from_metadata_dict(
        cls,
        data: dict[str, object],
        *,
        image_bytes: bytes | None = None,
    ) -> "GroundingRecord":
        bbox = data["bbox_norm"]
        pt = data["point_norm"]
        assert isinstance(bbox, (list, tuple)) and len(bbox) == 4
        assert isinstance(pt, (list, tuple)) and len(pt) == 2
        tags_raw = data.get("tags") or []
        return cls(
            sample_id=str(data["sample_id"]),
            source=str(data["source"]),
            split=str(data["split"]),
            width=int(data["width"]),  # type: ignore[arg-type]
            height=int(data["height"]),  # type: ignore[arg-type]
            instruction=str(data["instruction"]),
            raw_label=str(data.get("raw_label", "")),
            bbox_norm=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
            point_norm=(float(pt[0]), float(pt[1])),
            element_type=str(data.get("element_type", "other")),
            app_or_domain=str(data.get("app_or_domain", "unknown")),
            tags=tuple(str(t) for t in tags_raw),  # type: ignore[union-attr]
            image_sha256=str(data.get("image_sha256", "")),
            image_dhash=str(data.get("image_dhash", "")),
            image_path=str(data.get("image_path", "")),
            image_bytes=image_bytes,
        )


PARQUET_SCHEMA = pa.schema(
    [
        ("sample_id", pa.string()),
        ("source", pa.string()),
        ("split", pa.string()),
        ("width", pa.int32()),
        ("height", pa.int32()),
        ("instruction", pa.string()),
        ("raw_label", pa.string()),
        ("bbox_x1", pa.float32()),
        ("bbox_y1", pa.float32()),
        ("bbox_x2", pa.float32()),
        ("bbox_y2", pa.float32()),
        ("point_x", pa.float32()),
        ("point_y", pa.float32()),
        ("element_type", pa.string()),
        ("app_or_domain", pa.string()),
        ("tags", pa.list_(pa.string())),
        ("image_sha256", pa.string()),
        ("image_dhash", pa.string()),
        ("image_path", pa.string()),
        ("image_bytes", pa.binary()),
    ]
)


def write_parquet_shard(
    records: Sequence[GroundingRecord],
    path: str | Path,
    *,
    compression: str = "zstd",
) -> Path:
    """Write a sequence of GroundingRecords to a self-contained Parquet shard."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    columns = {
        "sample_id": [r.sample_id for r in records],
        "source": [r.source for r in records],
        "split": [r.split for r in records],
        "width": [r.width for r in records],
        "height": [r.height for r in records],
        "instruction": [r.instruction for r in records],
        "raw_label": [r.raw_label for r in records],
        "bbox_x1": [r.bbox_norm[0] for r in records],
        "bbox_y1": [r.bbox_norm[1] for r in records],
        "bbox_x2": [r.bbox_norm[2] for r in records],
        "bbox_y2": [r.bbox_norm[3] for r in records],
        "point_x": [r.point_norm[0] for r in records],
        "point_y": [r.point_norm[1] for r in records],
        "element_type": [r.element_type for r in records],
        "app_or_domain": [r.app_or_domain for r in records],
        "tags": [list(r.tags) for r in records],
        "image_sha256": [r.image_sha256 for r in records],
        "image_dhash": [r.image_dhash for r in records],
        "image_path": [r.image_path for r in records],
        "image_bytes": [r.image_bytes if r.image_bytes is not None else b"" for r in records],
    }
    table = pa.table(columns, schema=PARQUET_SCHEMA)
    pq.write_table(table, out_path, compression=compression)
    return out_path


def read_parquet_shard(
    path: str | Path,
    *,
    load_image_bytes: bool = True,
) -> list[GroundingRecord]:
    """Read GroundingRecords from a Parquet shard."""
    cols = [f.name for f in PARQUET_SCHEMA if load_image_bytes or f.name != "image_bytes"]
    table = pq.read_table(path, columns=cols)
    rows = table.to_pylist()
    records: list[GroundingRecord] = []
    for row in rows:
        raw_bytes = row.get("image_bytes") if load_image_bytes else None
        if raw_bytes == b"":
            raw_bytes = None
        records.append(
            GroundingRecord(
                sample_id=row["sample_id"],
                source=row["source"],
                split=row["split"],
                width=int(row["width"]),
                height=int(row["height"]),
                instruction=row["instruction"],
                raw_label=row["raw_label"],
                bbox_norm=(
                    float(row["bbox_x1"]),
                    float(row["bbox_y1"]),
                    float(row["bbox_x2"]),
                    float(row["bbox_y2"]),
                ),
                point_norm=(float(row["point_x"]), float(row["point_y"])),
                element_type=row["element_type"],
                app_or_domain=row["app_or_domain"],
                tags=tuple(row["tags"] or ()),
                image_sha256=row["image_sha256"],
                image_dhash=row["image_dhash"],
                image_path=row["image_path"],
                image_bytes=raw_bytes,
            )
        )
    return records


def write_jsonl_manifest(records: Iterable[GroundingRecord], path: str | Path) -> Path:
    """Write lightweight JSONL metadata manifest (no image bytes)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r.to_metadata_dict(), ensure_ascii=False) + "\n")
    return out_path


def read_jsonl_manifest(path: str | Path) -> list[GroundingRecord]:
    """Load GroundingRecord metadata entries from a JSONL manifest."""
    records: list[GroundingRecord] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(GroundingRecord.from_metadata_dict(json.loads(line)))
    return records
