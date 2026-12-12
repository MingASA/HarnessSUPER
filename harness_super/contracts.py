"""The task boundary. Only trusted tasks may execute programs or define success."""

from dataclasses import dataclass
from typing import Protocol

Config = dict[str, int]


@dataclass(frozen=True)
class Observation:
    valid: bool
    latency_us: float | None
    samples_us: list[float]
    detail: str
    source: str
    gpu_seconds: float = 0.0


class Task(Protocol):
    name: str
    fingerprint: str
    space: dict[str, list[int]]
    initial: Config

    def evaluate(self, config: Config, seed: int) -> Observation: ...
