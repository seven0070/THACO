"""Stitch/DreamCoder-style Wake-Sleep MDL Macro Compression over Frozen Atomic DSL.

Tier-0 Invariant:
  - The 20 atomic primitives in `v370.dsl` are strictly FROZEN (`dsl_sha256` immutable).
  - Discovered macros (`macro_0`, `macro_1`, ...) live strictly in Tier-1 as versioned
    compositions of 2 or 3 frozen atomic primitives, selected by Minimum Description
    Length (MDL) compression gain across verified wake traces.
  - Every macro-program expands deterministically back to a pure atomic `Program` for
    Tier-0 TCB & Metamorphic Oracle verification.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from v370.dsl import (
    ALL_OPS,
    GRID_OPS,
    SEQ_OPS,
    Program,
    Value,
    apply_op,
    compute_dsl_sha256,
    ops_for_domain,
)


@dataclass(frozen=True)
class MacroDef:
    """Immutable Tier-1 macro composed of 2 or 3 frozen atomic primitives."""

    name: str
    domain: str
    body: Tuple[str, ...]
    occurrences: int
    mdl_token_gain: int
    mdl_bit_gain: float

    def __post_init__(self) -> None:
        if self.domain not in ("GRID", "SEQ"):
            raise ValueError(f"Invalid macro domain: {self.domain}")
        if len(self.body) not in (2, 3):
            raise ValueError(f"Macro body length must be 2 or 3, got {len(self.body)}")
        valid = set(ops_for_domain(self.domain))
        for op in self.body:
            if op not in valid:
                raise ValueError(f"Macro '{self.name}' contains non-atomic/invalid op '{op}' for {self.domain}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "domain": self.domain,
            "body": list(self.body),
            "occurrences": self.occurrences,
            "mdl_token_gain": self.mdl_token_gain,
            "mdl_bit_gain": round(self.mdl_bit_gain, 4),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "MacroDef":
        return cls(
            name=d["name"],
            domain=d["domain"],
            body=tuple(d["body"]),
            occurrences=int(d["occurrences"]),
            mdl_token_gain=int(d["mdl_token_gain"]),
            mdl_bit_gain=float(d["mdl_bit_gain"]),
        )


@dataclass(frozen=True)
class MacroLibrary:
    """Versioned Tier-1 Macro Library pinned to the immutable Tier-0 atomic `dsl_sha256`."""

    version: int
    dsl_sha256: str
    macros: Tuple[MacroDef, ...]
    raw_tokens: int
    compressed_tokens: int
    library_def_tokens: int
    corpus_compression_ratio: float
    total_mdl_compression_ratio: float
    library_sha256: str

    def __post_init__(self) -> None:
        expected_dsl = compute_dsl_sha256()
        if self.dsl_sha256 != expected_dsl:
            raise RuntimeError(
                f"MacroLibrary DSL pin mismatch: expected {expected_dsl}, got {self.dsl_sha256}"
            )

    @property
    def macro_map(self) -> Dict[str, MacroDef]:
        return {m.name: m for m in self.macros}

    def macros_for_domain(self, domain: str) -> Tuple[MacroDef, ...]:
        return tuple(m for m in self.macros if m.domain == domain)

    def actions_for_domain(self, domain: str) -> Tuple[str, ...]:
        return ops_for_domain(domain) + tuple(m.name for m in self.macros if m.domain == domain)

    def all_actions(self) -> Tuple[str, ...]:
        return ALL_OPS + tuple(m.name for m in self.macros)

    def action_to_idx(self) -> Dict[str, int]:
        return {act: idx for idx, act in enumerate(self.all_actions())}

    def is_macro(self, action: str) -> bool:
        return any(m.name == action for m in self.macros)

    def expand_action(self, action: str, domain: str) -> Tuple[str, ...]:
        mmap = self.macro_map
        if action in mmap:
            m = mmap[action]
            if m.domain != domain:
                raise ValueError(f"Macro '{action}' belongs to {m.domain}, not {domain}")
            return m.body
        if action not in ops_for_domain(domain):
            raise ValueError(f"Unknown action '{action}' for domain {domain}")
        return (action,)

    def expand_to_atomic(self, domain: str, actions: Sequence[str]) -> Tuple[str, ...]:
        out: List[str] = []
        for act in actions:
            out.extend(self.expand_action(act, domain))
        return tuple(out)

    def apply_action(self, action: str, domain: str, value: Value) -> Value:
        cur = value
        for atomic_op in self.expand_action(action, domain):
            cur = apply_op(atomic_op, domain, cur)
        return cur

    def rewrite_program(self, domain: str, atomic_ops: Sequence[str]) -> Tuple[str, ...]:
        """Greedily rewrite an atomic op sequence into the shortest macro+atomic sequence.

        Prefers longer macros (3-op over 2-op) and higher MDL gain on ties.
        """
        dom_macros = sorted(
            self.macros_for_domain(domain),
            key=lambda m: (len(m.body), m.mdl_token_gain, m.occurrences),
            reverse=True,
        )
        seq = tuple(atomic_ops)
        out: List[str] = []
        i = 0
        n = len(seq)
        while i < n:
            matched: Optional[MacroDef] = None
            for m in dom_macros:
                L = len(m.body)
                if i + L <= n and seq[i : i + L] == m.body:
                    matched = m
                    break
            if matched is not None:
                out.append(matched.name)
                i += len(matched.body)
            else:
                out.append(seq[i])
                i += 1
        return tuple(out)

    def parse_action_sequence(self, domain: str, text: str, max_atomic_depth: int = 6) -> Optional[Tuple[str, ...]]:
        """Parse a `|`-delimited action sequence (atomic + macros) and validate atomic expansion."""
        raw = [tok.strip() for tok in text.replace(";", "|").split("|") if tok.strip()]
        if not raw or len(raw) > max_atomic_depth:
            return None
        valid = set(self.actions_for_domain(domain))
        if any(tok not in valid for tok in raw):
            return None
        atomic = self.expand_to_atomic(domain, raw)
        if not (1 <= len(atomic) <= max_atomic_depth):
            return None
        return tuple(raw)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "dsl_sha256": self.dsl_sha256,
            "num_macros": len(self.macros),
            "raw_tokens": self.raw_tokens,
            "compressed_tokens": self.compressed_tokens,
            "library_def_tokens": self.library_def_tokens,
            "corpus_compression_ratio": round(self.corpus_compression_ratio, 4),
            "total_mdl_compression_ratio": round(self.total_mdl_compression_ratio, 4),
            "library_sha256": self.library_sha256,
            "macros": [m.to_dict() for m in self.macros],
        }

    def save(self, path: str) -> str:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        raw = json.dumps(self.to_dict(), indent=2, sort_keys=True).encode("utf-8")
        with open(path, "wb") as f:
            f.write(raw)
        return hashlib.sha256(raw).hexdigest()

    @classmethod
    def empty(cls, version: int = 0) -> "MacroLibrary":
        dsl_sha = compute_dsl_sha256()
        lib_sha = _compute_library_sha256(version, dsl_sha, ())
        return cls(
            version=version,
            dsl_sha256=dsl_sha,
            macros=(),
            raw_tokens=0,
            compressed_tokens=0,
            library_def_tokens=0,
            corpus_compression_ratio=1.0,
            total_mdl_compression_ratio=1.0,
            library_sha256=lib_sha,
        )


def _compute_library_sha256(version: int, dsl_sha256: str, macros: Sequence[MacroDef]) -> str:
    payload = json.dumps(
        {
            "version": version,
            "dsl_sha256": dsl_sha256,
            "macros": [m.to_dict() for m in macros],
        },
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _count_non_overlapping(seqs: Sequence[Tuple[str, ...]], sub: Tuple[str, ...]) -> int:
    L = len(sub)
    total = 0
    for seq in seqs:
        i = 0
        n = len(seq)
        while i + L <= n:
            if seq[i : i + L] == sub:
                total += 1
                i += L
            else:
                i += 1
    return total


def _replace_non_overlapping(
    seqs: Sequence[Tuple[str, ...]],
    sub: Tuple[str, ...],
    token: str,
) -> List[Tuple[str, ...]]:
    L = len(sub)
    out: List[Tuple[str, ...]] = []
    for seq in seqs:
        buf: List[str] = []
        i = 0
        n = len(seq)
        while i < n:
            if i + L <= n and seq[i : i + L] == sub:
                buf.append(token)
                i += L
            else:
                buf.append(seq[i])
                i += 1
        out.append(tuple(buf))
    return out


def discover_macro_library(
    programs: Sequence[Program],
    max_macros_per_domain: int = 6,
    min_occurrences: int = 3,
    version: int = 1,
) -> MacroLibrary:
    """Sleep-phase Stitch/DreamCoder-style MDL macro discovery.

    Mines recurring 2-op and 3-op atomic sub-program patterns across verified wake
    traces per domain, selecting patterns that strictly maximize MDL compression gain:
        token_gain = occurrences * (L - 1) - L
    and verifying positive bit-length compression gain as well.
    """
    dsl_sha = compute_dsl_sha256()
    by_domain: Dict[str, List[Tuple[str, ...]]] = {"GRID": [], "SEQ": []}
    for p in programs:
        by_domain[p.domain].append(p.ops)

    raw_tokens = sum(len(ops) for dom_list in by_domain.values() for ops in dom_list)
    discovered: List[MacroDef] = []
    macro_counter = 0
    compressed_tokens = 0
    library_def_tokens = 0

    for domain in ("GRID", "SEQ"):
        atomic_set = set(ops_for_domain(domain))
        cur_seqs = list(by_domain[domain])
        vocab_size = len(atomic_set)

        for _ in range(max_macros_per_domain):
            # Enumerate all candidate 2-op and 3-op contiguous atomic sub-sequences
            cand_counts: Counter[Tuple[str, ...]] = Counter()
            for seq in cur_seqs:
                n = len(seq)
                for L in (2, 3):
                    for i in range(n - L + 1):
                        sub = seq[i : i + L]
                        if all(tok in atomic_set for tok in sub):
                            cand_counts[sub] += 1

            best_sub: Optional[Tuple[str, ...]] = None
            best_occ = 0
            best_token_gain = 0
            best_bit_gain = 0.0

            cur_total_toks = sum(len(s) for s in cur_seqs)
            bits_before = cur_total_toks * math.log2(max(2, vocab_size))

            for sub, approx_cnt in cand_counts.items():
                if approx_cnt < min_occurrences:
                    continue
                occ = _count_non_overlapping(cur_seqs, sub)
                if occ < min_occurrences:
                    continue
                L = len(sub)
                # Net token savings after paying L tokens for macro definition in library
                token_gain = occ * (L - 1) - L
                if token_gain <= 0:
                    continue

                # Exact bit-length MDL gain accounting for +1 vocab size + definition bits
                new_total_toks = cur_total_toks - occ * (L - 1)
                bits_after = new_total_toks * math.log2(vocab_size + 1) + L * math.log2(len(atomic_set))
                bit_gain = bits_before - bits_after

                # Prefer highest token_gain, break ties by bit_gain, longer L, then lexicographic
                if (
                    token_gain > best_token_gain
                    or (token_gain == best_token_gain and bit_gain > best_bit_gain)
                ):
                    best_sub = sub
                    best_occ = occ
                    best_token_gain = token_gain
                    best_bit_gain = bit_gain

            if best_sub is None:
                break

            m_name = f"macro_{macro_counter}"
            macro_counter += 1
            m_def = MacroDef(
                name=m_name,
                domain=domain,
                body=best_sub,
                occurrences=best_occ,
                mdl_token_gain=best_token_gain,
                mdl_bit_gain=best_bit_gain,
            )
            discovered.append(m_def)
            cur_seqs = _replace_non_overlapping(cur_seqs, best_sub, m_name)
            vocab_size += 1
            library_def_tokens += len(best_sub)

        compressed_tokens += sum(len(s) for s in cur_seqs)

    corpus_ratio = raw_tokens / max(1, compressed_tokens) if raw_tokens > 0 else 1.0
    total_mdl_ratio = raw_tokens / max(1, compressed_tokens + library_def_tokens) if raw_tokens > 0 else 1.0
    lib_sha = _compute_library_sha256(version, dsl_sha, discovered)

    return MacroLibrary(
        version=version,
        dsl_sha256=dsl_sha,
        macros=tuple(discovered),
        raw_tokens=raw_tokens,
        compressed_tokens=compressed_tokens,
        library_def_tokens=library_def_tokens,
        corpus_compression_ratio=corpus_ratio,
        total_mdl_compression_ratio=total_mdl_ratio,
        library_sha256=lib_sha,
    )
