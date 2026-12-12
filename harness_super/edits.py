"""Capability checks used by every proposer. Grants are fixed by the run owner.

A point edit replaces one field or one pre-imaged line. A swap may replace
a search operator, a team, or a complete validated program. Neither has
access to the task, journal, credentials, budget or deployment gate.
"""

from copy import deepcopy

from .policy_code import edit_line
from .working import digest, preset, validate

FIELDS = {
    "window": "memory",
    "score": "evolution",
    "prompt": "feedback",
    "feedback": "feedback",
    "estimate": "evaluation",
}
NODE = {"count": "schedule", "parent": "topology", "op": "search"}
SCOPES = frozenset([*FIELDS.values(), *NODE.values(), "team"])
DEFAULTS = {"feedback": "restart", "estimate": "median"}


def diff(old, new):
    changes = []

    def add(key, scope, before, after):
        if before != after:
            changes.append(dict(path=key, scope=scope, before=before, after=after))

    for k, scope in FIELDS.items():
        add(k, scope, old.get(k, DEFAULTS.get(k)), new.get(k, DEFAULTS.get(k)))
    for i in range(max(len(old["nodes"]), len(new["nodes"]))):
        a = old["nodes"][i] if i < len(old["nodes"]) else None
        b = new["nodes"][i] if i < len(new["nodes"]) else None
        if not a or not b:
            add(f"nodes.{i}", "team", a, b)
        for k, scope in NODE.items():
            add(f"nodes.{i}.{k}", scope, (a or {}).get(k), (b or {}).get(k))
    return changes


def authorize(old, new, space, grants, request=None):
    validate(new, space)
    changes = diff(old, new)
    if not changes:
        raise ValueError("no semantic change")
    denied = {entry["scope"] for entry in changes} - set(grants)
    if denied:
        raise ValueError(f"outside grants: {sorted(denied)}")
    kind = "point" if len(changes) == 1 and changes[0]["scope"] != "search" else "swap"
    if not request and any(
        c["path"] == "score" and (isinstance(c["before"], dict) or isinstance(c["after"], dict))
        for c in changes
    ):
        kind = "swap"
    if request:
        kind = request["mode"]
        if kind == "point" and len(changes) != 1:
            raise ValueError("point must change one field")
    return dict(
        mode=kind,
        base=digest(old),
        target=digest(new),
        changes=changes,
        request=request,
        rollback=digest(old),
    )


def apply_edit(old, edit, space, grants=SCOPES):
    if not isinstance(edit, dict) or edit.get("base") != digest(old):
        raise ValueError("missing or stale policy hash")
    new = deepcopy(old)
    keys = set(edit) - {"mode", "base"}
    if edit.get("mode") == "swap":
        if keys == {"preset"}:
            new = preset(edit["preset"])
        elif keys == {"program"}:
            new = deepcopy(edit["program"])
        elif keys == {"search", "node"}:
            i = edit["node"]
            if type(i) is not int or not 0 <= i < len(new["nodes"]):
                raise ValueError("unknown worker")
            new["nodes"][i]["op"] = edit["search"]
        else:
            raise ValueError("choose one replacement")
    elif edit.get("mode") == "point":
        if keys == {"line", "before", "after"}:
            if not isinstance(new["score"], dict):
                raise ValueError("this policy has no Python scoring function")
            new["score"]["python"] = edit_line(
                new["score"]["python"], edit["line"], edit["before"], edit["after"]
            )
        elif keys == {"path", "before", "after"}:
            path = edit["path"]
            if path in FIELDS:
                container, k = new, path
            elif path in {f"nodes.{i}.{k}" for i in range(len(new["nodes"])) for k in NODE}:
                _, i, k = path.split(".")
                container = new["nodes"][int(i)]
                if k == "op":
                    raise ValueError("use a search swap")
            else:
                raise ValueError("unknown writable field")
            if container.get(k, DEFAULTS.get(k)) != edit["before"]:
                raise ValueError("stale field preimage")
            if k == "score" and (
                isinstance(edit["before"], dict) or isinstance(edit["after"], dict)
            ):
                raise ValueError("use a line edit for code or swap the policy")
            container[k] = deepcopy(edit["after"])
        else:
            raise ValueError("choose one line or field")
    else:
        raise ValueError("unknown edit mode")
    return new, authorize(old, new, space, grants, edit)
