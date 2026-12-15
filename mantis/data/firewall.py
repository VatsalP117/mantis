"""Strict Train/Eval Leakage Firewall for Mantis.

Guarantees zero exact OR near-duplicate image leakage between frozen evaluation
benchmarks (ScreenSpot-v2, ScreenSpot-Pro, Everyday macOS 100) and training data
by indexing both exact SHA-256 hashes and 64-bit perceptual dHashes (catches
resized or re-compressed copies of held-out screenshots).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable, Sequence

from mantis.data.schema import GroundingRecord, dhash_hamming_distance


@dataclass
class FirewallAuditReport:
    """Verifiable audit counters emitted by LeakageFirewall.filter_training_records."""

    eval_images_indexed: int
    dhash_threshold: int
    train_checked: int = 0
    dropped_eval_exact_sha256: int = 0
    dropped_eval_perceptual_dhash: int = 0
    dropped_train_duplicate_pair: int = 0
    passed: int = 0

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


class LeakageFirewall:
    """Blocks any training sample matching a frozen eval screenshot or duplicate pair."""

    def __init__(self, *, dhash_threshold: int = 4) -> None:
        if dhash_threshold < 0:
            raise ValueError(f"dhash_threshold must be >= 0, got {dhash_threshold}")
        self.dhash_threshold = dhash_threshold
        self._eval_sha256: set[str] = set()
        self._eval_dhashes: list[str] = []
        self._eval_dhash_set: set[str] = set()

    def register_eval_records(self, records: Iterable[GroundingRecord]) -> int:
        """Index frozen evaluation records into the firewall."""
        added = 0
        for rec in records:
            if rec.image_sha256 and rec.image_sha256 not in self._eval_sha256:
                self._eval_sha256.add(rec.image_sha256)
                added += 1
            if rec.image_dhash and rec.image_dhash not in self._eval_dhash_set:
                self._eval_dhash_set.add(rec.image_dhash)
                self._eval_dhashes.append(rec.image_dhash)
        return added

    def check_eval_leak(self, record: GroundingRecord) -> str | None:
        """Return leak reason if record matches any indexed eval screenshot, else None."""
        if record.image_sha256 and record.image_sha256 in self._eval_sha256:
            return "exact_sha256"
        if record.image_dhash:
            if record.image_dhash in self._eval_dhash_set:
                return "perceptual_dhash"
            for eval_h in self._eval_dhashes:
                if dhash_hamming_distance(record.image_dhash, eval_h) <= self.dhash_threshold:
                    return "perceptual_dhash"
        return None

    def filter_training_records(
        self,
        records: Sequence[GroundingRecord],
        *,
        deduplicate_train_pairs: bool = True,
    ) -> tuple[list[GroundingRecord], FirewallAuditReport]:
        """Remove any training sample leaking into eval or duplicating an existing train pair."""
        report = FirewallAuditReport(
            eval_images_indexed=max(len(self._eval_sha256), len(self._eval_dhashes)),
            dhash_threshold=self.dhash_threshold,
        )
        seen_train_keys: set[tuple[str, str, int, int]] = set()
        clean: list[GroundingRecord] = []

        for rec in records:
            report.train_checked += 1
            leak = self.check_eval_leak(rec)
            if leak == "exact_sha256":
                report.dropped_eval_exact_sha256 += 1
                continue
            if leak == "perceptual_dhash":
                report.dropped_eval_perceptual_dhash += 1
                continue

            if deduplicate_train_pairs:
                # Bucket point center to 2% grid + normalized instruction + image hash
                img_key = rec.image_dhash or rec.image_sha256 or rec.sample_id
                pair_key = (
                    img_key,
                    rec.instruction.strip().lower(),
                    int(round(rec.point_norm[0] * 50)),
                    int(round(rec.point_norm[1] * 50)),
                )
                if pair_key in seen_train_keys:
                    report.dropped_train_duplicate_pair += 1
                    continue
                seen_train_keys.add(pair_key)

            clean.append(rec)
            report.passed += 1

        return clean, report
