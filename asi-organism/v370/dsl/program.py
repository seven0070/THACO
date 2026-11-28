"""Immutable compositional Program AST and DSL integrity hashing."""

from __future__ import annotations

import hashlib
import inspect
from dataclasses import dataclass
from typing import Optional, Tuple

from .primitives import (
    ALL_OPS,
    GRID_OPS,
    SEQ_OPS,
    Value,
    apply_op,
    compute_primitives_sha256,
    ops_for_domain,
)

MAX_PROGRAM_DEPTH = 6


@dataclass(frozen=True)
class Program:
    domain: str
    ops: Tuple[str, ...]

    def __post_init__(self) -> None:
        if self.domain not in ("GRID", "SEQ"):
            raise ValueError(f"Invalid domain: {self.domain}")
        if not (1 <= len(self.ops) <= MAX_PROGRAM_DEPTH):
            raise ValueError(f"Program length must be in 1..{MAX_PROGRAM_DEPTH}, got {len(self.ops)}")
        valid = set(ops_for_domain(self.domain))
        for op in self.ops:
            if op not in valid:
                raise ValueError(f"Invalid op '{op}' for domain {self.domain}")

    @property
    def depth(self) -> int:
        return len(self.ops)

    def to_str(self) -> str:
        return " | ".join(self.ops)

    def to_compact(self) -> str:
        return "|".join(self.ops)

    @classmethod
    def parse(cls, domain: str, text: str) -> Optional["Program"]:
        raw = [tok.strip() for tok in text.replace(";", "|").split("|") if tok.strip()]
        if not raw or len(raw) > MAX_PROGRAM_DEPTH:
            return None
        valid = set(ops_for_domain(domain))
        if any(tok not in valid for tok in raw):
            return None
        return cls(domain=domain, ops=tuple(raw))

    def execute(self, value: Value) -> Optional[Value]:
        cur = value
        try:
            for op in self.ops:
                cur = apply_op(op, self.domain, cur)
            return cur
        except Exception:
            return None

    def trace_states(self, value: Value) -> Optional[Tuple[Value, ...]]:
        states = [value]
        cur = value
        try:
            for op in self.ops:
                cur = apply_op(op, self.domain, cur)
                states.append(cur)
            return tuple(states)
        except Exception:
            return None


def compute_dsl_sha256() -> str:
    h = hashlib.sha256()
    h.update(compute_primitives_sha256().encode("utf-8"))
    src = inspect.getsource(inspect.getmodule(Program))
    h.update(src.encode("utf-8"))
    h.update(("|".join(ALL_OPS) + "::" + "|".join(GRID_OPS) + "::" + "|".join(SEQ_OPS)).encode("utf-8"))
    return h.hexdigest()
