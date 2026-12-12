"""Process-local registry for trusted Python proposal functions.

Register reviewed code before starting a session and bump its version when its
behavior changes. Functions must derive their decisions solely from the arguments.
The adapter copies inputs to prevent accidental state leakage. It provides no
sandbox for Python code and never resolves a program string as an import.
"""

import json
import re
from collections.abc import Callable

from .contracts import Config, Task

Proposal = Callable[[dict, list[dict], Config, int], Config]
_REGISTRY: dict[str, tuple[Proposal, str]] = {}


def register(name: str, propose: Proposal, version: str) -> None:
    """Expose a bare name such as 'maximin' as the worker op 'plugin:maximin'."""
    if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]*", name):
        raise ValueError("expected a bare plugin identifier")
    if not callable(propose) or not isinstance(version, str) or not version.strip():
        raise ValueError("expected a callable and a nonempty plugin version")
    op = f"plugin:{name}"
    if op in _REGISTRY:
        raise ValueError(f"already registered {op}")
    _REGISTRY[op] = propose, version


def names() -> set[str]:
    return set(_REGISTRY)


def versions() -> dict[str, str]:
    return {op: _REGISTRY[op][1] for op in sorted(_REGISTRY)}


def call(op: str, task: Task, history: list[dict], base: Config, seed: int) -> Config:
    """Call propose(task_view, branch_rows, base, seed) on detached JSON data."""
    from .working import valid_config

    if op not in _REGISTRY:
        raise ValueError(f"unregistered worker {op!r}")
    propose, _ = _REGISTRY[op]
    space = task.space
    view = {"name": task.name, "space": space}
    fields = ("config", "valid", "us", "noise")
    rows = [{k: h[k] for k in fields if k in h} for h in history]
    args = json.loads(json.dumps([view, rows, base, seed], sort_keys=True, allow_nan=False))
    result = propose(*args)
    if not valid_config(result, space):
        raise ValueError(f"{op} proposed a configuration outside the task space")
    return {k: result[k] for k in space}
