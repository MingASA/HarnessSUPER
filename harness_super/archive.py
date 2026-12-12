"""Offline dispatch search over one private Humming / ForgeKernel H200 ledger.

The only action is to route each M to an already measured kernel. This does
not run the kernel, validate arbitrary code, or model a new GPU measurement.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import geometric_mean

from .contracts import Config, Observation

_SHAPES = (8, 128, 1024)
_KEYS = tuple(f"m{m}" for m in _SHAPES)
_PROTOCOL = "forge-humming-h200-dispatch-v1"
_REQUIRED = {
    "round",
    "archive_round",
    "evaluation_archive_round",
    "measurement_id",
    "m",
    "status",
    "finite_and_correct",
    "timing_exclusion",
    "failed_recheck_jobs",
    "gpu_condition",
    "us",
    "max_cosine_error",
    "correctness_input_groups",
    "timed_input_groups",
}


@dataclass(frozen=True)
class _Kernel:
    archive: int
    evaluation: int
    latencies: tuple[float, ...]


def _admitted(row: dict[str, str]) -> bool:
    if (
        row["status"] != "PASSED"
        or row["finite_and_correct"] != "True"
        or row["timing_exclusion"] != ""
        or row["failed_recheck_jobs"] != ""
        or row["gpu_condition"] not in ("dedicated_preferred", "dedicated_recheck")
        or row["correctness_input_groups"] != "3"
        or row["timed_input_groups"] != "3"
        or not row["measurement_id"]
    ):
        return False
    try:
        us = float(row["us"])
        error = float(row["max_cosine_error"])
    except (TypeError, ValueError):
        return False
    return math.isfinite(us) and us > 0 and 0 <= error <= 1e-4


def _read_pool(data: bytes) -> tuple[_Kernel, ...]:
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""))
    missing = _REQUIRED.difference(reader.fieldnames or ())
    if missing:
        raise ValueError(f"Missing candidate ledger fields: {sorted(missing)}")
    grouped: dict[int, dict[int, dict[str, str]]] = {}
    for row in reader:
        number, m = int(row["round"]), int(row["m"])
        group = grouped.setdefault(number, {})
        if number < 1 or m not in _SHAPES or m in group:
            raise ValueError(f"Invalid or duplicate candidate row: round={number}, M={m}")
        group[m] = row

    eligible = []
    for number in sorted(grouped):
        group = grouped[number]
        if len(group) != len(_SHAPES) or not all(map(_admitted, group.values())):
            continue
        ids = {
            (int(r["archive_round"]), int(r["evaluation_archive_round"]), r["measurement_id"])
            for r in group.values()
        }
        if len(ids) != 1:
            raise ValueError(f"Inconsistent provenance in round {number}")
        archive, evaluation, _ = ids.pop()
        eligible.append(_Kernel(archive, evaluation, tuple(float(group[m]["us"]) for m in _SHAPES)))
    if not eligible:
        raise ValueError("No complete, admissible Humming candidates")
    if len({k.archive for k in eligible}) != len(eligible):
        raise ValueError("Duplicate archive identity")
    # Retain a reproducible starting point. Do not expose time order or a
    # performance ranking via the remaining categorical knob values.
    eligible[1:] = sorted(
        eligible[1:], key=lambda k: hashlib.sha256(f"{_PROTOCOL}/{k.archive}".encode()).digest()
    )
    return tuple(eligible)


class HummingReplay:
    name = "archive"

    def __init__(self, root: Path):
        # Follow the upstream ledger's convention for its unlabelled main task.
        label = root / "experiment_variant.json"
        self.variant = json.loads(label.read_bytes())["name"] if label.exists() else "gate-up-w4a8"
        if self.variant not in ("gate-up-w4a8", "gate-up-w4a16", "down-w4a8"):
            raise ValueError("Unknown Humming workload")
        data = (root / "results" / "candidate_shapes.csv").read_bytes()
        self._pool = _read_pool(data)
        digest = hashlib.sha256(data).hexdigest()
        self.fingerprint = f"{_PROTOCOL}/{self.variant}/{digest}"
        self.space = {key: list(range(len(self._pool))) for key in _KEYS}
        self.initial = dict.fromkeys(_KEYS, 0)

    def evaluate(self, config: Config, seed: int) -> Observation:
        # A repeated lookup does not create another independent timing sample.
        if config.keys() != self.initial.keys() or any(
            type(v) is not int or not 0 <= v < len(self._pool) for v in config.values()
        ):
            raise ValueError("Expected one valid integer dispatch index per shape")
        selected = [self._pool[config[key]] for key in _KEYS]
        latency = geometric_mean(k.latencies[i] for i, k in enumerate(selected))
        # This manifest resolves the proposed dispatch back to archived sources
        # and retest aliases without copying code, traces or other candidates.
        manifest = {
            "ledger": self.fingerprint,
            "dispatch": {
                key: {"archive_round": k.archive, "evaluation_archive_round": k.evaluation}
                for key, k in zip(_KEYS, selected)
            },
        }
        return Observation(
            valid=True,
            latency_us=latency,
            samples_us=[latency],
            detail=f"Frozen H200 {self.variant} replay; geometric mean of three archive medians",
            source=json.dumps(manifest, sort_keys=True),
        )


def make_archive(path: str) -> HummingReplay:
    """Load a local experiment directory, never the separate holdout reports."""
    return HummingReplay(Path(path))
