"""THACO v47.0 — Zero-LLM Autonomous Python Code Synthesizer & Self-Modifier.

TRUST BOUNDARY INVARIANT:
  - Pure Python 3.12 stdlib ONLY (zero external dependencies, zero numpy, zero LLM calls).
  - Tier-0 Strict AST Allowlist (`ALLOWED_AST_NODES`, `ALLOWED_BUILTINS`, `ALLOWED_METHODS`)
    — allowlist-only, never a weak blocklist.
  - Bottom-Up + Evolutionary AST Program Synthesizer (`AutonomousPythonSynthesizer`)
    guided by behavioral test-case pass rate + numeric closeness + MDL parsimony
    and bounded by `LoopStallGovernor`.
  - MDL Skill Library (`LearnedSkillLibrary`) persists verified synthesized functions
    to `asi-organism/v470/results/synthesized_skills.json` for compositional reuse.
  - Self-Modification Engine (`SelfCodeEvolver`) verifies candidate patches in an
    isolated subprocess sandbox and atomically promotes (`tempfile` + `os.replace`)
    with a `MerkleChain` receipt, or automatically rolls back on any gate failure.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Collection, Dict, List, Optional, Sequence, Tuple

from .loop_governor import LoopStallGovernor, canonical_ast_hash

TRUST_TIER = "TIER_0_ZERO_LLM_SYNTHESIZER"

DEFAULT_SKILL_LIBRARY_PATH = (
    Path(__file__).resolve().parent / "results" / "synthesized_skills.json"
)

# ---------------------------------------------------------------------------
# Strict Tier-0 AST Allowlist (Allowlist-Only, NOT a weak blocklist)
# ---------------------------------------------------------------------------

ALLOWED_AST_NODES: frozenset[type[ast.AST]] = frozenset(
    {
        # Module / Function / Statements
        ast.Module,
        ast.FunctionDef,
        ast.arguments,
        ast.arg,
        ast.Return,
        ast.Assign,
        ast.AugAssign,
        ast.AnnAssign,
        ast.Expr,
        ast.Pass,
        ast.Break,
        ast.Continue,
        ast.If,
        ast.For,
        ast.While,
        # Expressions
        ast.BinOp,
        ast.UnaryOp,
        ast.BoolOp,
        ast.Compare,
        ast.IfExp,
        ast.Call,
        ast.Subscript,
        ast.Slice,
        ast.Attribute,
        ast.Name,
        ast.Load,
        ast.Store,
        ast.Constant,
        ast.List,
        ast.Tuple,
        ast.Set,
        ast.Dict,
        ast.ListComp,
        ast.SetComp,
        ast.DictComp,
        ast.GeneratorExp,
        ast.comprehension,
        # Arithmetic / Unary / Boolean / Comparison Operators
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.FloorDiv,
        ast.Mod,
        ast.Pow,
        ast.UAdd,
        ast.USub,
        ast.Not,
        ast.Invert,
        ast.And,
        ast.Or,
        ast.Eq,
        ast.NotEq,
        ast.Lt,
        ast.LtE,
        ast.Gt,
        ast.GtE,
        ast.In,
        ast.NotIn,
        ast.Is,
        ast.IsNot,
    }
)

ALLOWED_BUILTINS: frozenset[str] = frozenset(
    {
        "range",
        "len",
        "sum",
        "min",
        "max",
        "abs",
        "sorted",
        "reversed",
        "enumerate",
        "zip",
        "round",
        "int",
        "float",
        "str",
        "bool",
        "list",
        "dict",
        "set",
        "tuple",
        "all",
        "any",
        "map",
        "filter",
        "True",
        "False",
        "None",
    }
)

ALLOWED_METHODS: frozenset[str] = frozenset(
    {
        "append",
        "extend",
        "insert",
        "pop",
        "count",
        "index",
        "keys",
        "values",
        "items",
        "get",
        "lower",
        "upper",
        "strip",
        "split",
        "join",
        "replace",
        "startswith",
        "endswith",
        "encode",
        "hexdigest",
    }
)

SAFE_BUILTINS_DICT: Dict[str, Any] = {
    "range": range,
    "len": len,
    "sum": sum,
    "min": min,
    "max": max,
    "abs": abs,
    "sorted": sorted,
    "reversed": reversed,
    "enumerate": enumerate,
    "zip": zip,
    "round": round,
    "int": int,
    "float": float,
    "str": str,
    "bool": bool,
    "list": list,
    "dict": dict,
    "set": set,
    "tuple": tuple,
    "all": all,
    "any": any,
    "map": map,
    "filter": filter,
    "True": True,
    "False": False,
    "None": None,
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def ast_node_count(node: ast.AST) -> int:
    """Return total AST node count for MDL parsimony scoring."""
    return sum(1 for _ in ast.walk(node))


def verify_ast_allowlist(
    source_or_node: str | ast.AST,
    *,
    allow_hashlib: bool = False,
    allowed_skill_names: Collection[str] = (),
) -> Tuple[bool, str]:
    """Verify code strictly against the Tier-0 AST allowlist.

    Allowlist-only: any AST node type, builtin, attribute, or name outside the
    explicitly permitted set is rejected immediately.
    """
    if isinstance(source_or_node, str):
        try:
            tree = ast.parse(source_or_node)
        except SyntaxError as exc:
            return False, f"syntax_error: {exc.msg}"
    else:
        tree = source_or_node

    permitted_skills = set(allowed_skill_names)
    local_names: set[str] = set()

    # Collect defined function names, parameters, comprehension targets, and assigned locals
    for node in ast.walk(tree):
        if type(node) not in ALLOWED_AST_NODES:
            return False, f"disallowed_ast_node:{type(node).__name__}"

        if isinstance(node, ast.FunctionDef):
            if not node.name.isidentifier():
                return False, f"disallowed_fn_name:{node.name}"
            if node.name.startswith("_"):
                return False, f"disallowed_private_fn:{node.name}"
            if node.decorator_list:
                return False, "disallowed_decorators"
            local_names.add(node.name)
            for a in node.args.args + node.args.posonlyargs + node.args.kwonlyargs:
                if not a.arg.isidentifier():
                    return False, f"disallowed_arg_name:{a.arg}"
                if a.arg.startswith("_"):
                    return False, f"disallowed_private_arg:{a.arg}"
                local_names.add(a.arg)
            if node.args.vararg or node.args.kwarg:
                return False, "disallowed_varargs"
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            if node.id.startswith("_"):
                return False, f"disallowed_private_var:{node.id}"
            local_names.add(node.id)
        elif isinstance(node, ast.comprehension):
            for tgt in ast.walk(node.target):
                if isinstance(tgt, ast.Name):
                    if tgt.id.startswith("_"):
                        return False, f"disallowed_private_comp_var:{tgt.id}"
                    local_names.add(tgt.id)
        elif isinstance(node, ast.For):
            for tgt in ast.walk(node.target):
                if isinstance(tgt, ast.Name):
                    if tgt.id.startswith("_"):
                        return False, f"disallowed_private_loop_var:{tgt.id}"
                    local_names.add(tgt.id)

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, (int, float, str, bool, type(None))):
                return False, f"disallowed_constant_type:{type(node.value).__name__}"
        elif isinstance(node, ast.Attribute):
            if not isinstance(node.ctx, ast.Load):
                return False, f"disallowed_attr_ctx:{type(node.ctx).__name__}"
            if node.attr.startswith("_"):
                return False, f"disallowed_dunder_attr:{node.attr}"
            if isinstance(node.value, ast.Name) and node.value.id == "hashlib":
                if not (allow_hashlib and node.attr == "sha256"):
                    return False, f"disallowed_hashlib_attr:{node.attr}"
            elif node.attr not in ALLOWED_METHODS:
                return False, f"disallowed_method:{node.attr}"
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id.startswith("_"):
                return False, f"disallowed_private_name:{node.id}"
            allowed = (
                node.id in local_names
                or node.id in ALLOWED_BUILTINS
                or node.id in permitted_skills
                or (allow_hashlib and node.id == "hashlib")
            )
            if not allowed:
                return False, f"disallowed_name:{node.id}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                fn_id = node.func.id
                allowed_call = (
                    fn_id in ALLOWED_BUILTINS
                    or fn_id in permitted_skills
                    or fn_id in local_names
                )
                if not allowed_call:
                    return False, f"disallowed_call:{fn_id}"
            elif isinstance(node.func, ast.Attribute):
                if isinstance(node.func.value, ast.Name) and node.func.value.id == "hashlib":
                    if not (allow_hashlib and node.func.attr == "sha256"):
                        return False, f"disallowed_hashlib_call:{node.func.attr}"
                elif node.func.attr not in ALLOWED_METHODS:
                    return False, f"disallowed_method_call:{node.func.attr}"
            else:
                return False, f"disallowed_call_target:{type(node.func).__name__}"

    return True, "TIER0_AST_ALLOWLIST_OK"


# ---------------------------------------------------------------------------
# Cryptographic Merkle Audit Chain (Self-contained Tier-0 Stdlib)
# ---------------------------------------------------------------------------


@dataclass
class MerkleBlock:
    index: int
    event: str
    payload: Dict[str, Any]
    prev_hash: str
    block_hash: str


class MerkleChain:
    """Cryptographic SHA-256 Merkle audit chain with boot_verify() tamper detection."""

    def __init__(self, genesis_seed: str = "THACO_V470_AUTONOMOUS_CODER") -> None:
        self.blocks: List[MerkleBlock] = []
        self.append("GENESIS", {"seed": genesis_seed})

    @staticmethod
    def _hash_block(index: int, event: str, payload: Dict[str, Any], prev_hash: str) -> str:
        body = json.dumps(
            {"index": index, "event": event, "payload": payload, "prev_hash": prev_hash},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(body).hexdigest()

    def append(self, event: str, payload: Dict[str, Any]) -> MerkleBlock:
        idx = len(self.blocks)
        prev = self.blocks[-1].block_hash if self.blocks else "0" * 64
        h = self._hash_block(idx, event, payload, prev)
        blk = MerkleBlock(index=idx, event=event, payload=payload, prev_hash=prev, block_hash=h)
        self.blocks.append(blk)
        return blk

    def boot_verify(self) -> bool:
        prev = "0" * 64
        for idx, blk in enumerate(self.blocks):
            if blk.index != idx or blk.prev_hash != prev:
                return False
            if blk.block_hash != self._hash_block(blk.index, blk.event, blk.payload, blk.prev_hash):
                return False
            prev = blk.block_hash
        return len(self.blocks) > 0

    def head_hash(self) -> str:
        return self.blocks[-1].block_hash if self.blocks else "0" * 64


# ---------------------------------------------------------------------------
# MDL Skill Library (LearnedSkillLibrary)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SynthesizedSkill:
    name: str
    arg_names: Tuple[str, ...]
    arg_types: Tuple[str, ...]
    return_type: str
    source: str
    ast_sha256: str
    ast_nodes: int
    created_utc: str
    receipt_sha256: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "arg_names": list(self.arg_names),
            "arg_types": list(self.arg_types),
            "return_type": self.return_type,
            "source": self.source,
            "ast_sha256": self.ast_sha256,
            "ast_nodes": self.ast_nodes,
            "created_utc": self.created_utc,
            "receipt_sha256": self.receipt_sha256,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SynthesizedSkill":
        return cls(
            name=str(data["name"]),
            arg_names=tuple(str(x) for x in data.get("arg_names", ())),
            arg_types=tuple(str(x) for x in data.get("arg_types", ())),
            return_type=str(data.get("return_type", "int")),
            source=str(data["source"]),
            ast_sha256=str(data.get("ast_sha256", "")),
            ast_nodes=int(data.get("ast_nodes", 0)),
            created_utc=str(data.get("created_utc", "")),
            receipt_sha256=str(data.get("receipt_sha256", "")),
        )


class LearnedSkillLibrary:
    """Persists verified synthesized Python skills to JSON for compositional reuse."""

    def __init__(self, path: Optional[Path | str] = None) -> None:
        self.path = Path(path) if path is not None else DEFAULT_SKILL_LIBRARY_PATH
        self._lock = threading.Lock()
        self._skills: Dict[str, SynthesizedSkill] = {}
        self.load()

    def load(self) -> None:
        with self._lock:
            self._skills.clear()
            if not self.path.is_file():
                return
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
            except Exception:
                return
            entries = raw.get("skills", []) if isinstance(raw, dict) else []
            for item in entries:
                try:
                    skill = SynthesizedSkill.from_dict(item)
                    ok, _ = verify_ast_allowlist(
                        skill.source, allowed_skill_names=list(self._skills.keys())
                    )
                    if ok:
                        self._skills[skill.name] = skill
                except Exception:
                    continue

    def _save_unlocked(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": "v47.0",
            "updated_utc": _utc_now_iso(),
            "skills_count": len(self._skills),
            "skills": [s.to_dict() for s in self._skills.values()],
        }
        data = json.dumps(payload, indent=2)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(self.path.parent),
            prefix=".skills_tmp_",
            suffix=".json",
            delete=False,
        ) as tf:
            tf.write(data)
            tmp_name = tf.name
        os.replace(tmp_name, self.path)

    def save(self) -> None:
        with self._lock:
            self._save_unlocked()

    def add_skill(self, skill: SynthesizedSkill, *, persist: bool = True) -> None:
        with self._lock:
            existing = self._skills.get(skill.name)
            # MDL preference: keep shorter AST if skill name already exists
            if existing is not None and existing.ast_nodes <= skill.ast_nodes:
                return
            self._skills[skill.name] = skill
            if persist:
                self._save_unlocked()

    def get_skill(self, name: str) -> Optional[SynthesizedSkill]:
        with self._lock:
            return self._skills.get(name)

    def list_skills(self) -> List[SynthesizedSkill]:
        with self._lock:
            return list(self._skills.values())

    def count(self) -> int:
        with self._lock:
            return len(self._skills)

    def build_namespace(
        self, skill_names: Optional[Sequence[str]] = None
    ) -> Dict[str, Callable[..., Any]]:
        """Compile verified skills in dependency order into a safe callable dict."""
        ns: Dict[str, Any] = dict(SAFE_BUILTINS_DICT)
        ns["__builtins__"] = SAFE_BUILTINS_DICT
        with self._lock:
            skills_snapshot = list(self._skills.values())
            all_names = set(self._skills.keys())
        target_names = set(skill_names) if skill_names is not None else all_names
        compiled: Dict[str, Callable[..., Any]] = {}
        loaded_names: List[str] = []
        for skill in skills_snapshot:
            if skill.name not in target_names:
                continue
            ok, _ = verify_ast_allowlist(skill.source, allowed_skill_names=loaded_names)
            if not ok:
                continue
            try:
                code_obj = compile(ast.parse(skill.source), f"<skill:{skill.name}>", "exec")
                exec(code_obj, ns, ns)  # noqa: S102 — Tier-0 AST allowlist verified above
                fn = ns.get(skill.name)
                if callable(fn):
                    compiled[skill.name] = fn
                    loaded_names.append(skill.name)
            except Exception:
                continue
        return compiled

    def match_instinct(self, spec: "SynthesisSpec") -> Optional[SynthesizedSkill]:
        """Fast O(N_skills) instinct lookup for an already-learned compatible skill."""
        if not spec.io_examples:
            return None
        skills_snapshot = self.list_skills()
        if not skills_snapshot:
            return None
        all_skill_names = [s.name for s in skills_snapshot]
        compatible = [
            s
            for s in skills_snapshot
            if len(s.arg_names) == len(spec.arg_names)
            and s.arg_types == spec.arg_types
            and s.return_type == spec.return_type
        ]
        if not compatible:
            return None
        compatible.sort(key=lambda s: s.ast_nodes)
        skill_ns = self.build_namespace(all_skill_names)

        for skill in compatible:
            ok, _ = verify_ast_allowlist(
                skill.source,
                allow_hashlib=spec.allow_hashlib,
                allowed_skill_names=all_skill_names,
            )
            if not ok:
                continue
            ns: Dict[str, Any] = dict(SAFE_BUILTINS_DICT)
            ns["__builtins__"] = SAFE_BUILTINS_DICT
            ns.update(skill_ns)
            if spec.allow_hashlib:
                ns["hashlib"] = hashlib
            try:
                tree = ast.parse(skill.source)
                code_obj = compile(tree, f"<instinct:{skill.name}>", "exec")
                exec(code_obj, ns, ns)  # noqa: S102 — verified by Tier-0 AST allowlist
                callable_fn = ns.get(skill.name)
                if not callable(callable_fn):
                    continue
            except Exception:
                continue

            all_io_ok = True
            for args, expected in spec.io_examples:
                try:
                    got = callable_fn(*copy.deepcopy(args))
                except Exception:
                    all_io_ok = False
                    break
                if got == expected and type(got) is type(expected):
                    continue
                if (
                    isinstance(got, (int, float))
                    and isinstance(expected, (int, float))
                    and not isinstance(got, bool)
                    and abs(float(got) - float(expected)) < 1e-9
                ):
                    continue
                all_io_ok = False
                break
            if not all_io_ok:
                continue

            if spec.property_checks:
                prop_ok = True
                for check in spec.property_checks:
                    try:
                        if not check(callable_fn):
                            prop_ok = False
                            break
                    except Exception:
                        prop_ok = False
                        break
                if not prop_ok:
                    continue

            return skill
        return None


# ---------------------------------------------------------------------------
# Synthesis Specification & Result
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SynthesisSpec:
    name: str
    arg_names: Tuple[str, ...]
    arg_types: Tuple[str, ...]
    return_type: str
    io_examples: Tuple[Tuple[Tuple[Any, ...], Any], ...]
    property_checks: Tuple[Callable[[Callable[..., Any]], bool], ...] = ()
    allow_hashlib: bool = False
    allowed_skills: Optional[Tuple[str, ...]] = None


@dataclass(frozen=True)
class SynthesisResult:
    ok: bool
    name: str
    source: str
    ast_sha256: str
    ast_nodes: int
    candidates_evaluated: int
    generations: int
    elapsed_ms: float
    used_skills: Tuple[str, ...]
    governor_status: str
    receipt_sha256: str
    error: str = ""
    instinct_hit: bool = False

    @property
    def search_stats(self) -> Dict[str, Any]:
        return {
            "candidates_evaluated": self.candidates_evaluated,
            "generations": self.generations,
            "elapsed_ms": self.elapsed_ms,
            "governor_status": self.governor_status,
            "instinct_hit": self.instinct_hit,
        }


# ---------------------------------------------------------------------------
# Bottom-Up + Evolutionary AST Program Synthesizer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ExprCand:
    node: ast.expr
    expr_type: str
    size: int


def _make_fn_def(
    name: str,
    arg_names: Sequence[str],
    body_stmts: List[ast.stmt],
) -> ast.FunctionDef:
    fn = ast.FunctionDef(
        name=name,
        args=ast.arguments(
            posonlyargs=[],
            args=[ast.arg(arg=a) for a in arg_names],
            kwonlyargs=[],
            kw_defaults=[],
            defaults=[],
        ),
        body=body_stmts,
        decorator_list=[],
        returns=None,
    )
    ast.fix_missing_locations(fn)
    return fn


def _unparse_fn(fn: ast.FunctionDef) -> str:
    ast.fix_missing_locations(fn)
    return ast.unparse(fn)


def _is_numeric_type(t: str) -> bool:
    return t in ("int", "float", "number")


def _is_list_type(t: str) -> bool:
    return t.startswith("list[") and t.endswith("]")


def _elem_type(list_type: str) -> str:
    if _is_list_type(list_type):
        return list_type[5:-1]
    return "int"


def _default_return_expr(return_type: str) -> ast.expr:
    if return_type == "float":
        return ast.Constant(value=0.0)
    if return_type == "bool":
        return ast.Constant(value=False)
    if return_type == "str":
        return ast.Constant(value="")
    if _is_list_type(return_type):
        return ast.List(elts=[], ctx=ast.Load())
    return ast.Constant(value=0)


class AutonomousPythonSynthesizer:
    """Zero-LLM Bottom-Up + Evolutionary AST Program Synthesizer."""

    def __init__(
        self,
        skill_library: Optional[LearnedSkillLibrary] = None,
        *,
        seed: int = 42,
        max_generations: int = 24,
        population_size: int = 48,
        max_candidates: int = 2500,
    ) -> None:
        self.skill_library = skill_library or LearnedSkillLibrary()
        self.seed = int(seed)
        self.max_generations = int(max_generations)
        self.population_size = int(population_size)
        self.max_candidates = int(max_candidates)

    def _compatible_skills(self, spec: SynthesisSpec) -> List[SynthesizedSkill]:
        all_skills = self.skill_library.list_skills()
        if spec.allowed_skills is not None:
            allowed = set(spec.allowed_skills)
            return [s for s in all_skills if s.name in allowed and s.name != spec.name]
        return [s for s in all_skills if s.name != spec.name]

    def _enumerate_scalar_exprs(
        self,
        scalar_vars: List[Tuple[str, str]],
        list_vars: List[Tuple[str, str]],
        skills: List[SynthesizedSkill],
    ) -> List[_ExprCand]:
        exprs: List[_ExprCand] = []
        seen_dumps: set[str] = set()

        def add_expr(node: ast.expr, etype: str, size: int) -> None:
            d = ast.dump(node, annotate_fields=False)
            if d not in seen_dumps:
                seen_dumps.add(d)
                exprs.append(_ExprCand(node=node, expr_type=etype, size=size))

        # Constants
        for c in (0, 1, 2):
            add_expr(ast.Constant(value=c), "int", 1)

        # Scalar args
        for vname, vtype in scalar_vars:
            add_expr(ast.Name(id=vname, ctx=ast.Load()), vtype, 1)

        # List reductions (len, sum, min, max)
        for lname, ltype in list_vars:
            lname_node = ast.Name(id=lname, ctx=ast.Load())
            add_expr(
                ast.Call(func=ast.Name(id="len", ctx=ast.Load()), args=[lname_node], keywords=[]),
                "int",
                2,
            )
            if _is_numeric_type(_elem_type(ltype)):
                add_expr(
                    ast.Call(func=ast.Name(id="sum", ctx=ast.Load()), args=[lname_node], keywords=[]),
                    _elem_type(ltype),
                    2,
                )
                # Mean: sum(L) / len(L)
                add_expr(
                    ast.BinOp(
                        left=ast.Call(func=ast.Name(id="sum", ctx=ast.Load()), args=[lname_node], keywords=[]),
                        op=ast.Div(),
                        right=ast.Call(func=ast.Name(id="len", ctx=ast.Load()), args=[lname_node], keywords=[]),
                    ),
                    "float",
                    4,
                )

        # Unary & simple binary ops on scalar vars
        base_scalars = [e for e in exprs if _is_numeric_type(e.expr_type) and isinstance(e.node, ast.Name)]
        for e in base_scalars:
            add_expr(ast.BinOp(left=copy.deepcopy(e.node), op=ast.Mult(), right=copy.deepcopy(e.node)), e.expr_type, 2)
            add_expr(ast.Call(func=ast.Name(id="abs", ctx=ast.Load()), args=[copy.deepcopy(e.node)], keywords=[]), e.expr_type, 2)
            add_expr(ast.BinOp(left=copy.deepcopy(e.node), op=ast.Add(), right=ast.Constant(value=1)), e.expr_type, 2)
            add_expr(ast.BinOp(left=copy.deepcopy(e.node), op=ast.Sub(), right=ast.Constant(value=1)), e.expr_type, 2)
            add_expr(ast.BinOp(left=copy.deepcopy(e.node), op=ast.Mult(), right=ast.Constant(value=2)), e.expr_type, 2)

        # Pairwise scalar ops & clamping when >= 2 scalar vars exist
        if len(base_scalars) >= 2:
            for i in range(len(base_scalars)):
                for j in range(len(base_scalars)):
                    if i == j:
                        continue
                    a, b = base_scalars[i], base_scalars[j]
                    for op in (ast.Add(), ast.Sub(), ast.Mult()):
                        add_expr(ast.BinOp(left=copy.deepcopy(a.node), op=op, right=copy.deepcopy(b.node)), "int", 3)
                    add_expr(
                        ast.Call(func=ast.Name(id="min", ctx=ast.Load()), args=[copy.deepcopy(a.node), copy.deepcopy(b.node)], keywords=[]),
                        "int",
                        3,
                    )
                    add_expr(
                        ast.Call(func=ast.Name(id="max", ctx=ast.Load()), args=[copy.deepcopy(a.node), copy.deepcopy(b.node)], keywords=[]),
                        "int",
                        3,
                    )
        if len(base_scalars) >= 3:
            # min(max(x, lo), hi) pattern
            x_n, lo_n, hi_n = base_scalars[0].node, base_scalars[1].node, base_scalars[2].node
            add_expr(
                ast.Call(
                    func=ast.Name(id="min", ctx=ast.Load()),
                    args=[
                        ast.Call(
                            func=ast.Name(id="max", ctx=ast.Load()),
                            args=[copy.deepcopy(x_n), copy.deepcopy(lo_n)],
                            keywords=[],
                        ),
                        copy.deepcopy(hi_n),
                    ],
                    keywords=[],
                ),
                "int",
                4,
            )

        # Learned skill calls on scalar/list arguments
        all_var_exprs = [
            _ExprCand(ast.Name(id=v, ctx=ast.Load()), vt, 1)
            for v, vt in (scalar_vars + list_vars)
        ]
        for sk in skills:
            if len(sk.arg_types) == 1:
                for ve in all_var_exprs:
                    if ve.expr_type == sk.arg_types[0] or (
                        _is_numeric_type(ve.expr_type) and _is_numeric_type(sk.arg_types[0])
                    ):
                        add_expr(
                            ast.Call(
                                func=ast.Name(id=sk.name, ctx=ast.Load()),
                                args=[copy.deepcopy(ve.node)],
                                keywords=[],
                            ),
                            sk.return_type,
                            2,
                        )
            elif len(sk.arg_types) == 2:
                for v1 in all_var_exprs:
                    for v2 in all_var_exprs:
                        if v1.expr_type == sk.arg_types[0] and v2.expr_type == sk.arg_types[1]:
                            add_expr(
                                ast.Call(
                                    func=ast.Name(id=sk.name, ctx=ast.Load()),
                                    args=[copy.deepcopy(v1.node), copy.deepcopy(v2.node)],
                                    keywords=[],
                                ),
                                sk.return_type,
                                3,
                            )

        return exprs

    def _enumerate_conditions(
        self,
        elem_var: str,
        elem_type: str,
        scalar_exprs: List[_ExprCand],
    ) -> List[Optional[ast.expr]]:
        conds: List[Optional[ast.expr]] = [None]
        if not _is_numeric_type(elem_type):
            return conds
        ev = ast.Name(id=elem_var, ctx=ast.Load())
        # Parity & sign checks
        conds.append(
            ast.Compare(
                left=ast.BinOp(left=copy.deepcopy(ev), op=ast.Mod(), right=ast.Constant(value=2)),
                ops=[ast.Eq()],
                comparators=[ast.Constant(value=0)],
            )
        )
        conds.append(
            ast.Compare(
                left=ast.BinOp(left=copy.deepcopy(ev), op=ast.Mod(), right=ast.Constant(value=2)),
                ops=[ast.NotEq()],
                comparators=[ast.Constant(value=0)],
            )
        )
        for cmp_op in (ast.Gt(), ast.GtE(), ast.Lt(), ast.LtE()):
            conds.append(ast.Compare(left=copy.deepcopy(ev), ops=[cmp_op], comparators=[ast.Constant(value=0)]))
        # Compare element against scalar expressions (e.g., thresholds, sum(L)/len(L))
        for se in scalar_exprs:
            if isinstance(se.node, ast.Constant) and se.node.value == 0:
                continue
            if isinstance(se.node, ast.Name) and se.node.id == elem_var:
                continue
            if _is_numeric_type(se.expr_type) and se.size <= 4:
                for cmp_op in (ast.Gt(), ast.Lt(), ast.GtE(), ast.LtE()):
                    conds.append(
                        ast.Compare(
                            left=copy.deepcopy(ev),
                            ops=[cmp_op],
                            comparators=[copy.deepcopy(se.node)],
                        )
                    )
        # Compound conditions (e.g. lo <= el <= hi, el > 0 and el > thresh)
        scalar_arg_nodes = [
            se.node
            for se in scalar_exprs
            if isinstance(se.node, ast.Name)
            and se.node.id != elem_var
            and _is_numeric_type(se.expr_type)
        ]
        for s_node in scalar_arg_nodes:
            conds.append(
                ast.BoolOp(
                    op=ast.And(),
                    values=[
                        ast.Compare(left=copy.deepcopy(ev), ops=[ast.Gt()], comparators=[ast.Constant(value=0)]),
                        ast.Compare(left=copy.deepcopy(ev), ops=[ast.Gt()], comparators=[copy.deepcopy(s_node)]),
                    ],
                )
            )
        if len(scalar_arg_nodes) >= 2:
            for i in range(len(scalar_arg_nodes)):
                for j in range(len(scalar_arg_nodes)):
                    if i == j:
                        continue
                    lo_n, hi_n = scalar_arg_nodes[i], scalar_arg_nodes[j]
                    conds.append(
                        ast.BoolOp(
                            op=ast.And(),
                            values=[
                                ast.Compare(left=copy.deepcopy(ev), ops=[ast.GtE()], comparators=[copy.deepcopy(lo_n)]),
                                ast.Compare(left=copy.deepcopy(ev), ops=[ast.LtE()], comparators=[copy.deepcopy(hi_n)]),
                            ],
                        )
                    )
                    conds.append(
                        ast.BoolOp(
                            op=ast.And(),
                            values=[
                                ast.Compare(left=copy.deepcopy(ev), ops=[ast.Gt()], comparators=[copy.deepcopy(lo_n)]),
                                ast.Compare(left=copy.deepcopy(ev), ops=[ast.Lt()], comparators=[copy.deepcopy(hi_n)]),
                            ],
                        )
                    )
        return conds

    def _generate_bottom_up_candidates(
        self,
        spec: SynthesisSpec,
        skills: List[SynthesizedSkill],
    ) -> List[ast.FunctionDef]:
        candidates: List[ast.FunctionDef] = []
        seen_hashes: set[str] = set()

        def register(fn: ast.FunctionDef) -> None:
            if len(candidates) >= self.max_candidates:
                return
            src = _unparse_fn(fn)
            h = canonical_ast_hash(src)
            if h not in seen_hashes:
                seen_hashes.add(h)
                candidates.append(fn)

        scalar_vars = [
            (n, t) for n, t in zip(spec.arg_names, spec.arg_types) if not _is_list_type(t)
        ]
        list_vars = [
            (n, t) for n, t in zip(spec.arg_names, spec.arg_types) if _is_list_type(t)
        ]

        # 1. Direct expression returns (including learned skill compositions!)
        top_scalars = self._enumerate_scalar_exprs(scalar_vars, list_vars, skills)
        for se in top_scalars:
            if se.expr_type == spec.return_type or (
                _is_numeric_type(se.expr_type) and _is_numeric_type(spec.return_type)
            ):
                register(_make_fn_def(spec.name, spec.arg_names, [ast.Return(value=copy.deepcopy(se.node))]))

        # Combinations of two top-level scalar expressions (e.g., skill(a) + skill(b), skill(a) - skill(b))
        skill_or_red_exprs = [
            e for e in top_scalars if isinstance(e.node, ast.Call) and _is_numeric_type(e.expr_type)
        ]
        for i in range(len(skill_or_red_exprs)):
            for j in range(len(skill_or_red_exprs)):
                if i == j:
                    continue
                for op in (ast.Add(), ast.Sub(), ast.Mult()):
                    expr = ast.BinOp(
                        left=copy.deepcopy(skill_or_red_exprs[i].node),
                        op=op,
                        right=copy.deepcopy(skill_or_red_exprs[j].node),
                    )
                    register(_make_fn_def(spec.name, spec.arg_names, [ast.Return(value=expr)]))

        # 2. Zip comprehensions for 2 list arguments (e.g., dot_product(a, b))
        if len(list_vars) >= 2:
            a_name, _ = list_vars[0]
            b_name, _ = list_vars[1]
            vx = "vx" if "vx" not in spec.arg_names else "el_a"
            vy = "vy" if "vy" not in spec.arg_names else "el_b"
            zip_call = ast.Call(
                func=ast.Name(id="zip", ctx=ast.Load()),
                args=[
                    ast.Name(id=a_name, ctx=ast.Load()),
                    ast.Name(id=b_name, ctx=ast.Load()),
                ],
                keywords=[],
            )
            for op in (ast.Mult(), ast.Add(), ast.Sub()):
                comp = ast.ListComp(
                    elt=ast.BinOp(
                        left=ast.Name(id=vx, ctx=ast.Load()),
                        op=op,
                        right=ast.Name(id=vy, ctx=ast.Load()),
                    ),
                    generators=[
                        ast.comprehension(
                            target=ast.Tuple(
                                elts=[
                                    ast.Name(id=vx, ctx=ast.Store()),
                                    ast.Name(id=vy, ctx=ast.Store()),
                                ],
                                ctx=ast.Store(),
                            ),
                            iter=copy.deepcopy(zip_call),
                            ifs=[],
                            is_async=0,
                        )
                    ],
                )
                if _is_list_type(spec.return_type):
                    register(_make_fn_def(spec.name, spec.arg_names, [ast.Return(value=comp)]))
                elif _is_numeric_type(spec.return_type):
                    for red in ("sum", "max", "min"):
                        call = ast.Call(
                            func=ast.Name(id=red, ctx=ast.Load()),
                            args=[copy.deepcopy(comp)],
                            keywords=[],
                        )
                        register(_make_fn_def(spec.name, spec.arg_names, [ast.Return(value=call)]))

        # 3. List comprehensions & reductions over each list argument (unfiltered first, then filtered)
        for lname, ltype in list_vars:
            et = _elem_type(ltype)
            elem_var = "el" if "el" not in spec.arg_names else "item_v"
            elem_scalars = self._enumerate_scalar_exprs(
                [(elem_var, et)] + scalar_vars, list_vars, skills
            )
            conds = self._enumerate_conditions(elem_var, et, elem_scalars)
            map_exprs = sorted([e for e in elem_scalars if e.size <= 4], key=lambda e: e.size)

            guard_stmt = ast.If(
                test=ast.UnaryOp(op=ast.Not(), operand=ast.Name(id=lname, ctx=ast.Load())),
                body=[ast.Return(value=_default_return_expr(spec.return_type))],
                orelse=[],
            )

            # Pass 1: Unfiltered comprehensions (cond is None) for all map_exprs
            for me in map_exprs:
                if len(candidates) >= self.max_candidates:
                    return candidates
                comp = ast.ListComp(
                    elt=copy.deepcopy(me.node),
                    generators=[
                        ast.comprehension(
                            target=ast.Name(id=elem_var, ctx=ast.Store()),
                            iter=ast.Name(id=lname, ctx=ast.Load()),
                            ifs=[],
                            is_async=0,
                        )
                    ],
                )
                if _is_list_type(spec.return_type):
                    register(_make_fn_def(spec.name, spec.arg_names, [ast.Return(value=comp)]))
                elif _is_numeric_type(spec.return_type):
                    for red in ("sum", "len"):
                        if red == "len" and not (
                            isinstance(me.node, ast.Name) and me.node.id == elem_var
                        ):
                            continue
                        call = ast.Call(
                            func=ast.Name(id=red, ctx=ast.Load()),
                            args=[copy.deepcopy(comp)],
                            keywords=[],
                        )
                        register(_make_fn_def(spec.name, spec.arg_names, [ast.Return(value=call)]))

            # Pass 2: Filtered comprehensions with compact map_exprs (size <= 2) across all conditions
            filtered_conds = [c for c in conds if c is not None]
            for me in [m for m in map_exprs if m.size <= 2]:
                for cond in filtered_conds:
                    if len(candidates) >= self.max_candidates:
                        return candidates
                    comp = ast.ListComp(
                        elt=copy.deepcopy(me.node),
                        generators=[
                            ast.comprehension(
                                target=ast.Name(id=elem_var, ctx=ast.Store()),
                                iter=ast.Name(id=lname, ctx=ast.Load()),
                                ifs=[copy.deepcopy(cond)],
                                is_async=0,
                            )
                        ],
                    )
                    if _is_list_type(spec.return_type):
                        register(_make_fn_def(spec.name, spec.arg_names, [ast.Return(value=comp)]))
                    elif _is_numeric_type(spec.return_type):
                        for red in ("sum", "len"):
                            if red == "len" and not (
                                isinstance(me.node, ast.Name) and me.node.id == elem_var
                            ):
                                continue
                            call = ast.Call(
                                func=ast.Name(id=red, ctx=ast.Load()),
                                args=[copy.deepcopy(comp)],
                                keywords=[],
                            )
                            register(_make_fn_def(spec.name, spec.arg_names, [ast.Return(value=call)]))
                            if any(isinstance(n, ast.Div) for n in ast.walk(cond)):
                                register(
                                    _make_fn_def(
                                        spec.name,
                                        spec.arg_names,
                                        [copy.deepcopy(guard_stmt), ast.Return(value=copy.deepcopy(call))],
                                    )
                                )

        # 4. General imperative For-loop accumulator generator:
        #    acc = 0; for el in L: [if <cond>:] acc = acc <op> <expr>; return acc
        if _is_numeric_type(spec.return_type):
            acc_var = "acc" if "acc" not in spec.arg_names else "acc_v"
            for lname, ltype in list_vars:
                et = _elem_type(ltype)
                elem_var = "el" if "el" not in spec.arg_names else "item_v"
                elem_scalars = self._enumerate_scalar_exprs(
                    [(elem_var, et)] + scalar_vars, list_vars, skills
                )
                conds = self._enumerate_conditions(elem_var, et, elem_scalars)
                map_exprs = sorted(
                    [e for e in elem_scalars if e.size <= 2 and _is_numeric_type(e.expr_type)],
                    key=lambda e: e.size,
                )

                # Emit counting loops (acc = acc + 1) and value accumulation loops
                acc_steps: List[Tuple[int, ast.operator, ast.expr]] = [
                    (0, ast.Add(), ast.Constant(value=1)),
                ]
                for me in map_exprs:
                    if isinstance(me.node, ast.Constant) and me.node.value in (0, 1):
                        continue
                    acc_steps.append((0, ast.Add(), me.node))
                    acc_steps.append((0, ast.Sub(), me.node))
                    acc_steps.append((1, ast.Mult(), me.node))

                for init_val, op, rhs_expr in acc_steps:
                    for cond in conds:
                        if len(candidates) >= self.max_candidates:
                            return candidates
                        init_stmt = ast.Assign(
                            targets=[ast.Name(id=acc_var, ctx=ast.Store())],
                            value=ast.Constant(value=0.0 if (spec.return_type == "float" and init_val == 0) else init_val),
                        )
                        update_stmt: ast.stmt = ast.Assign(
                            targets=[ast.Name(id=acc_var, ctx=ast.Store())],
                            value=ast.BinOp(
                                left=ast.Name(id=acc_var, ctx=ast.Load()),
                                op=copy.deepcopy(op),
                                right=copy.deepcopy(rhs_expr),
                            ),
                        )
                        loop_body: List[ast.stmt] = (
                            [ast.If(test=copy.deepcopy(cond), body=[update_stmt], orelse=[])]
                            if cond is not None
                            else [update_stmt]
                        )
                        for_stmt = ast.For(
                            target=ast.Name(id=elem_var, ctx=ast.Store()),
                            iter=ast.Name(id=lname, ctx=ast.Load()),
                            body=loop_body,
                            orelse=[],
                        )
                        ret_stmt = ast.Return(value=ast.Name(id=acc_var, ctx=ast.Load()))
                        register(_make_fn_def(spec.name, spec.arg_names, [init_stmt, for_stmt, ret_stmt]))

        # 5. Remaining larger filtered comprehensions (size > 2)
        for lname, ltype in list_vars:
            et = _elem_type(ltype)
            elem_var = "el" if "el" not in spec.arg_names else "item_v"
            elem_scalars = self._enumerate_scalar_exprs(
                [(elem_var, et)] + scalar_vars, list_vars, skills
            )
            conds = [c for c in self._enumerate_conditions(elem_var, et, elem_scalars) if c is not None]
            map_exprs = sorted([e for e in elem_scalars if 2 < e.size <= 4], key=lambda e: e.size)
            for me in map_exprs:
                for cond in conds:
                    if len(candidates) >= self.max_candidates:
                        return candidates
                    comp = ast.ListComp(
                        elt=copy.deepcopy(me.node),
                        generators=[
                            ast.comprehension(
                                target=ast.Name(id=elem_var, ctx=ast.Store()),
                                iter=ast.Name(id=lname, ctx=ast.Load()),
                                ifs=[copy.deepcopy(cond)],
                                is_async=0,
                            )
                        ],
                    )
                    if _is_list_type(spec.return_type):
                        register(_make_fn_def(spec.name, spec.arg_names, [ast.Return(value=comp)]))
                    elif _is_numeric_type(spec.return_type):
                        call = ast.Call(
                            func=ast.Name(id="sum", ctx=ast.Load()),
                            args=[copy.deepcopy(comp)],
                            keywords=[],
                        )
                        register(_make_fn_def(spec.name, spec.arg_names, [ast.Return(value=call)]))

        return candidates

    def _score_candidate(
        self,
        fn: ast.FunctionDef,
        spec: SynthesisSpec,
        skill_ns: Dict[str, Callable[..., Any]],
        allowed_skill_names: Sequence[str],
    ) -> Tuple[float, float, int]:
        """Return (fitness, pass_rate, passed_count)."""
        ok, _ = verify_ast_allowlist(
            fn,
            allow_hashlib=spec.allow_hashlib,
            allowed_skill_names=allowed_skill_names,
        )
        if not ok:
            return -10.0, 0.0, 0

        ns: Dict[str, Any] = dict(SAFE_BUILTINS_DICT)
        ns["__builtins__"] = SAFE_BUILTINS_DICT
        ns.update(skill_ns)
        if spec.allow_hashlib:
            ns["hashlib"] = hashlib

        try:
            mod = ast.Module(body=[fn], type_ignores=[])
            ast.fix_missing_locations(mod)
            code_obj = compile(mod, f"<synth:{spec.name}>", "exec")
            exec(code_obj, ns, ns)  # noqa: S102 — verified by Tier-0 AST allowlist
            callable_fn = ns[spec.name]
        except Exception:
            return -5.0, 0.0, 0

        total = len(spec.io_examples)
        if total == 0:
            return 0.0, 0.0, 0

        passed = 0
        closeness_sum = 0.0
        for args, expected in spec.io_examples:
            try:
                got = callable_fn(*copy.deepcopy(args))
            except Exception:
                continue
            if got == expected and type(got) is type(expected):
                passed += 1
                closeness_sum += 1.0
            elif isinstance(got, (int, float)) and isinstance(expected, (int, float)) and not isinstance(got, bool):
                if abs(float(got) - float(expected)) < 1e-9:
                    passed += 1
                    closeness_sum += 1.0
                else:
                    closeness_sum += 1.0 / (1.0 + abs(float(got) - float(expected)))

        pass_rate = passed / float(total)
        # Anti-shortcut property checks: any failure rejects the candidate immediately
        if passed == total and spec.property_checks:
            for check in spec.property_checks:
                try:
                    if not check(callable_fn):
                        return -1.0, 0.0, 0
                except Exception:
                    return -1.0, 0.0, 0

        closeness = closeness_sum / float(total)
        mdl_penalty = 0.0015 * ast_node_count(fn)
        fitness = pass_rate + 0.1 * closeness - mdl_penalty
        return fitness, pass_rate, passed

    def _mutate_fn(self, fn: ast.FunctionDef, rng: random.Random) -> ast.FunctionDef:
        mutated = copy.deepcopy(fn)
        nodes = list(ast.walk(mutated))
        mutable_targets = [
            n for n in nodes if isinstance(n, (ast.BinOp, ast.Compare, ast.Constant, ast.Call))
        ]
        if not mutable_targets:
            return mutated
        target = rng.choice(mutable_targets)
        if isinstance(target, ast.BinOp):
            target.op = rng.choice([ast.Add(), ast.Sub(), ast.Mult(), ast.Mod()])
        elif isinstance(target, ast.Compare) and target.ops:
            target.ops[0] = rng.choice([ast.Gt(), ast.GtE(), ast.Lt(), ast.LtE(), ast.Eq(), ast.NotEq()])
        elif isinstance(target, ast.Constant) and isinstance(target.value, int) and not isinstance(target.value, bool):
            target.value = rng.choice([0, 1, 2, -1, target.value + 1, max(0, target.value - 1)])
        elif isinstance(target, ast.Call) and isinstance(target.func, ast.Name):
            if target.func.id in ("sum", "min", "max", "len"):
                target.func.id = rng.choice(["sum", "min", "max", "len"])
        ast.fix_missing_locations(mutated)
        return mutated

    def _crossover_fn(
        self, a: ast.FunctionDef, b: ast.FunctionDef, rng: random.Random
    ) -> ast.FunctionDef:
        child = copy.deepcopy(a)
        if len(child.body) > 1 and len(b.body) > 1:
            child.body[0] = copy.deepcopy(b.body[0])
        elif child.body and b.body:
            if isinstance(child.body[-1], ast.Return) and isinstance(b.body[-1], ast.Return):
                if rng.random() < 0.5:
                    child.body[-1].value = copy.deepcopy(b.body[-1].value)
        ast.fix_missing_locations(child)
        return child

    def _verify_in_subprocess(self, source: str, spec: SynthesisSpec, skill_sources: List[str]) -> bool:
        """Execute synthesized function in an isolated subprocess against all io_examples."""
        harness = {
            "skill_sources": skill_sources,
            "source": source,
            "fn_name": spec.name,
            "io_examples": [[list(args), exp] for args, exp in spec.io_examples],
        }
        runner_code = (
            "import json, sys\n"
            "data = json.loads(sys.stdin.read())\n"
            "ns = {}\n"
            "for s in data['skill_sources']:\n"
            "    exec(s, ns, ns)\n"
            "exec(data['source'], ns, ns)\n"
            "fn = ns[data['fn_name']]\n"
            "for args, exp in data['io_examples']:\n"
            "    got = fn(*args)\n"
            "    if isinstance(exp, float):\n"
            "        if abs(float(got) - exp) >= 1e-9:\n"
            "            sys.exit(2)\n"
            "    elif got != exp:\n"
            "        sys.exit(2)\n"
            "sys.exit(0)\n"
        )
        try:
            proc = subprocess.run(
                [sys.executable, "-c", runner_code],
                input=json.dumps(harness),
                text=True,
                capture_output=True,
                timeout=5,
            )
            return proc.returncode == 0
        except Exception:
            return False

    @staticmethod
    def _adapt_skill_source(skill: SynthesizedSkill, spec: SynthesisSpec) -> str:
        """Adapt a matched skill's source to the target spec's name and arg_names."""
        if skill.name == spec.name and skill.arg_names == spec.arg_names:
            return skill.source
        tree = ast.parse(skill.source)
        if not tree.body or not isinstance(tree.body[0], ast.FunctionDef):
            return skill.source
        fn_def = tree.body[0]
        fn_def.name = spec.name
        if skill.arg_names != spec.arg_names:
            arg_map = dict(zip(skill.arg_names, spec.arg_names))
            # Rename any colliding local variables first so parameter renaming is capture-free
            existing_locals = {
                n.id
                for n in ast.walk(fn_def)
                if isinstance(n, ast.Name) and n.id not in arg_map
            }
            for new_arg in spec.arg_names:
                if new_arg in existing_locals:
                    safe_local = f"{new_arg}_v"
                    while safe_local in existing_locals or safe_local in spec.arg_names:
                        safe_local += "_"
                    for n in ast.walk(fn_def):
                        if isinstance(n, ast.Name) and n.id == new_arg:
                            n.id = safe_local
                    existing_locals.add(safe_local)
            for a in fn_def.args.args:
                if a.arg in arg_map:
                    a.arg = arg_map[a.arg]
            for n in ast.walk(fn_def):
                if isinstance(n, ast.Name) and n.id in arg_map:
                    n.id = arg_map[n.id]
        ast.fix_missing_locations(fn_def)
        return ast.unparse(fn_def)

    def synthesize(
        self,
        spec: SynthesisSpec,
        *,
        save_to_library: bool = True,
    ) -> SynthesisResult:
        t0 = time.perf_counter()
        rng = random.Random(self.seed)

        # Phase 0: Fast Instinct Skill-Matching (< 50 ms, 0 generations)
        instinct_skill = self.skill_library.match_instinct(spec)
        if instinct_skill is not None:
            all_lib_skills = self.skill_library.list_skills()
            all_lib_names = [s.name for s in all_lib_skills]
            all_lib_sources = [s.source for s in all_lib_skills if s.name != spec.name]
            instinct_src = self._adapt_skill_source(instinct_skill, spec)
            ast_ok, _ = verify_ast_allowlist(
                instinct_src,
                allow_hashlib=spec.allow_hashlib,
                allowed_skill_names=all_lib_names,
            )
            if ast_ok and self._verify_in_subprocess(instinct_src, spec, all_lib_sources):
                instinct_fn = ast.parse(instinct_src).body[0]
                ast_sha = canonical_ast_hash(instinct_src)
                nodes = ast_node_count(instinct_fn)
                used_skills = tuple(
                    sorted(
                        {
                            n.id
                            for n in ast.walk(instinct_fn)
                            if isinstance(n, ast.Name)
                            and n.id in all_lib_names
                            and n.id != spec.name
                        }
                    )
                )
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                rcpt = _sha256_str(f"INSTINCT_HIT|{spec.name}|{instinct_skill.name}|{ast_sha}")
                if save_to_library and spec.name != instinct_skill.name:
                    self.skill_library.add_skill(
                        SynthesizedSkill(
                            name=spec.name,
                            arg_names=spec.arg_names,
                            arg_types=spec.arg_types,
                            return_type=spec.return_type,
                            source=instinct_src,
                            ast_sha256=ast_sha,
                            ast_nodes=nodes,
                            created_utc=_utc_now_iso(),
                            receipt_sha256=rcpt,
                        ),
                        persist=True,
                    )
                return SynthesisResult(
                    ok=True,
                    name=spec.name,
                    source=instinct_src,
                    ast_sha256=ast_sha,
                    ast_nodes=nodes,
                    candidates_evaluated=1,
                    generations=0,
                    elapsed_ms=elapsed_ms,
                    used_skills=used_skills,
                    governor_status="INSTINCT_HIT",
                    receipt_sha256=rcpt,
                    instinct_hit=True,
                )

        skills = self._compatible_skills(spec)
        skill_names = [s.name for s in skills]
        skill_ns = self.skill_library.build_namespace(skill_names)
        skill_sources = [s.source for s in skills]

        # Phase 1: Bottom-Up AST Enumeration
        raw_candidates = self._generate_bottom_up_candidates(spec, skills)
        evaluated = 0
        scored: List[Tuple[float, float, int, ast.FunctionDef]] = []

        best_fn: Optional[ast.FunctionDef] = None
        best_fitness = -999.0
        best_pass_rate = 0.0

        for fn in raw_candidates:
            evaluated += 1
            fit, pr, _ = self._score_candidate(fn, spec, skill_ns, skill_names)
            scored.append((fit, pr, ast_node_count(fn), fn))
            if fit > best_fitness:
                best_fitness = fit
                best_pass_rate = pr
                best_fn = fn
            if pr >= 1.0:
                # Found a 100% passing candidate! Keep scanning only a few smaller ones for MDL, or accept
                break

        generations = 1
        governor = LoopStallGovernor(max_pivots=2)
        gov_status = "OK"

        # Phase 2: Evolutionary Mutation + Crossover if Phase 1 didn't reach 100%
        if best_pass_rate < 1.0 and scored:
            scored.sort(key=lambda x: x[0], reverse=True)
            population = [item[3] for item in scored[: self.population_size]]

            for gen in range(2, self.max_generations + 1):
                generations = gen
                if evaluated >= self.max_candidates:
                    break

                best_src = _unparse_fn(best_fn) if best_fn is not None else ""
                verdict = governor.observe_turn(
                    best_src,
                    residual_error=1.0 - best_pass_rate,
                    tool_sig=f"gen_{gen}",
                )
                gov_status = verdict.status
                if verdict.status == "ABORT":
                    break

                new_pop: List[ast.FunctionDef] = list(population[:8])
                seen_gen: set[str] = {canonical_ast_hash(_unparse_fn(f)) for f in new_pop}

                while len(new_pop) < self.population_size and evaluated < self.max_candidates:
                    if verdict.status == "PIVOT" or rng.random() < 0.7:
                        parent = rng.choice(population[:12])
                        child = self._mutate_fn(parent, rng)
                    else:
                        p1, p2 = rng.sample(population[:12], 2) if len(population) >= 2 else (population[0], population[0])
                        child = self._crossover_fn(p1, p2, rng)
                    chash = canonical_ast_hash(_unparse_fn(child))
                    if chash not in seen_gen:
                        seen_gen.add(chash)
                        new_pop.append(child)

                gen_scored: List[Tuple[float, float, int, ast.FunctionDef]] = []
                for fn in new_pop:
                    evaluated += 1
                    fit, pr, _ = self._score_candidate(fn, spec, skill_ns, skill_names)
                    gen_scored.append((fit, pr, ast_node_count(fn), fn))
                    if fit > best_fitness:
                        best_fitness = fit
                        best_pass_rate = pr
                        best_fn = fn
                    if pr >= 1.0:
                        break
                if best_pass_rate >= 1.0:
                    break
                gen_scored.sort(key=lambda x: x[0], reverse=True)
                population = [item[3] for item in gen_scored[: self.population_size]]

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        if best_fn is None or best_pass_rate < 1.0:
            err_msg = (
                f"Synthesis did not reach 100% pass rate (best={best_pass_rate:.2f}, "
                f"governor={gov_status}, evaluated={evaluated})"
            )
            rcpt = _sha256_str(f"SYNTH_FAIL|{spec.name}|{evaluated}|{elapsed_ms}|{gov_status}")
            return SynthesisResult(
                ok=False,
                name=spec.name,
                source=_unparse_fn(best_fn) if best_fn is not None else "",
                ast_sha256="",
                ast_nodes=0,
                candidates_evaluated=evaluated,
                generations=generations,
                elapsed_ms=elapsed_ms,
                used_skills=(),
                governor_status=gov_status,
                receipt_sha256=rcpt,
                error=err_msg,
            )

        src = _unparse_fn(best_fn)
        ast_sha = canonical_ast_hash(src)
        nodes = ast_node_count(best_fn)

        # Detect which learned skills were actually called in the winning AST
        used_skills = tuple(
            sorted(
                {
                    n.id
                    for n in ast.walk(best_fn)
                    if isinstance(n, ast.Name) and n.id in skill_names
                }
            )
        )

        # Isolated subprocess verification
        if not self._verify_in_subprocess(src, spec, skill_sources):
            rcpt = _sha256_str(f"SUBPROC_FAIL|{spec.name}|{ast_sha}")
            return SynthesisResult(
                ok=False,
                name=spec.name,
                source=src,
                ast_sha256=ast_sha,
                ast_nodes=nodes,
                candidates_evaluated=evaluated,
                generations=generations,
                elapsed_ms=elapsed_ms,
                used_skills=used_skills,
                governor_status=gov_status,
                receipt_sha256=rcpt,
                error="Failed isolated subprocess verification",
            )

        rcpt = _sha256_str(f"SYNTH_OK|{spec.name}|{ast_sha}|{nodes}|{evaluated}")
        if save_to_library:
            self.skill_library.add_skill(
                SynthesizedSkill(
                    name=spec.name,
                    arg_names=spec.arg_names,
                    arg_types=spec.arg_types,
                    return_type=spec.return_type,
                    source=src,
                    ast_sha256=ast_sha,
                    ast_nodes=nodes,
                    created_utc=_utc_now_iso(),
                    receipt_sha256=rcpt,
                ),
                persist=True,
            )

        return SynthesisResult(
            ok=True,
            name=spec.name,
            source=src,
            ast_sha256=ast_sha,
            ast_nodes=nodes,
            candidates_evaluated=evaluated,
            generations=generations,
            elapsed_ms=elapsed_ms,
            used_skills=used_skills,
            governor_status=gov_status,
            receipt_sha256=rcpt,
        )


# ---------------------------------------------------------------------------
# Self-Modification Engine (SelfCodeEvolver)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvolutionResult:
    promoted: bool
    rolled_back: bool
    target_file: str
    fn_name: str
    reason: str
    new_source: str
    ast_sha256: str
    receipt_sha256: str
    merkle_head_sha256: str


class SelfCodeEvolver:
    """Autonomously synthesizes, sandbox-verifies, and atomically promotes patches."""

    def __init__(
        self,
        synthesizer: Optional[AutonomousPythonSynthesizer] = None,
        merkle_chain: Optional[MerkleChain] = None,
    ) -> None:
        self.synthesizer = synthesizer or AutonomousPythonSynthesizer()
        self.merkle_chain = merkle_chain or MerkleChain()

    def _run_module_sandbox(
        self,
        module_source: str,
        spec: SynthesisSpec,
        metamorphic_checks: Sequence[Callable[[Callable[..., Any]], bool]],
    ) -> Tuple[bool, str]:
        # 1. Isolated subprocess test of the full patched module on io_examples
        harness = {
            "module_source": module_source,
            "fn_name": spec.name,
            "io_examples": [[list(args), exp] for args, exp in spec.io_examples],
        }
        runner_code = (
            "import json, sys\n"
            "data = json.loads(sys.stdin.read())\n"
            "ns = {}\n"
            "exec(data['module_source'], ns, ns)\n"
            "fn = ns[data['fn_name']]\n"
            "for args, exp in data['io_examples']:\n"
            "    got = fn(*args)\n"
            "    if isinstance(exp, float):\n"
            "        if abs(float(got) - exp) >= 1e-9:\n"
            "            sys.exit(2)\n"
            "    elif got != exp:\n"
            "        sys.exit(2)\n"
            "sys.exit(0)\n"
        )
        try:
            proc = subprocess.run(
                [sys.executable, "-c", runner_code],
                input=json.dumps(harness),
                text=True,
                capture_output=True,
                timeout=5,
            )
            if proc.returncode != 0:
                return False, f"subprocess_io_failed:rc={proc.returncode}"
        except Exception as exc:
            return False, f"subprocess_error:{exc}"

        # 2. Metamorphic & property checks on the AST-verified callable
        if metamorphic_checks or spec.property_checks:
            ns: Dict[str, Any] = dict(SAFE_BUILTINS_DICT)
            ns["__builtins__"] = SAFE_BUILTINS_DICT
            try:
                exec(compile(ast.parse(module_source), "<patched_module>", "exec"), ns, ns)  # noqa: S102
                fn = ns[spec.name]
                for chk in list(spec.property_checks) + list(metamorphic_checks):
                    if not chk(fn):
                        return False, "metamorphic_or_property_check_failed"
            except Exception as exc:
                return False, f"metamorphic_exec_error:{exc}"

        return True, "ALL_GATES_PASSED"

    def evolve_function(
        self,
        target_file: Path | str,
        fn_name: str,
        spec: SynthesisSpec,
        *,
        metamorphic_checks: Sequence[Callable[[Callable[..., Any]], bool]] = (),
    ) -> EvolutionResult:
        path = Path(target_file)
        if not path.is_file():
            blk = self.merkle_chain.append(
                "SELF_MOD_ROLLBACK",
                {"target": str(path), "fn_name": fn_name, "reason": "target_file_missing"},
            )
            return EvolutionResult(
                promoted=False,
                rolled_back=True,
                target_file=str(path),
                fn_name=fn_name,
                reason="target_file_missing",
                new_source="",
                ast_sha256="",
                receipt_sha256=blk.block_hash,
                merkle_head_sha256=self.merkle_chain.head_hash(),
            )

        orig_text = path.read_text(encoding="utf-8")
        orig_sha = _sha256_str(orig_text)
        try:
            mod_tree = ast.parse(orig_text)
        except SyntaxError as exc:
            blk = self.merkle_chain.append(
                "SELF_MOD_ROLLBACK",
                {"target": str(path), "fn_name": fn_name, "reason": f"target_syntax_error:{exc.msg}"},
            )
            return EvolutionResult(
                promoted=False,
                rolled_back=True,
                target_file=str(path),
                fn_name=fn_name,
                reason=f"target_syntax_error:{exc.msg}",
                new_source="",
                ast_sha256="",
                receipt_sha256=blk.block_hash,
                merkle_head_sha256=self.merkle_chain.head_hash(),
            )

        target_idx = None
        for idx, stmt in enumerate(mod_tree.body):
            if isinstance(stmt, ast.FunctionDef) and stmt.name == fn_name:
                target_idx = idx
                break
        if target_idx is None:
            blk = self.merkle_chain.append(
                "SELF_MOD_ROLLBACK",
                {"target": str(path), "fn_name": fn_name, "reason": "function_not_found"},
            )
            return EvolutionResult(
                promoted=False,
                rolled_back=True,
                target_file=str(path),
                fn_name=fn_name,
                reason="function_not_found",
                new_source="",
                ast_sha256="",
                receipt_sha256=blk.block_hash,
                merkle_head_sha256=self.merkle_chain.head_hash(),
            )

        # Synthesize replacement function from scratch
        synth_res = self.synthesizer.synthesize(spec, save_to_library=False)
        if not synth_res.ok:
            blk = self.merkle_chain.append(
                "SELF_MOD_ROLLBACK",
                {
                    "target": str(path),
                    "fn_name": fn_name,
                    "orig_sha256": orig_sha,
                    "reason": f"synthesis_failed:{synth_res.error}",
                },
            )
            return EvolutionResult(
                promoted=False,
                rolled_back=True,
                target_file=str(path),
                fn_name=fn_name,
                reason=f"synthesis_failed:{synth_res.error}",
                new_source="",
                ast_sha256="",
                receipt_sha256=blk.block_hash,
                merkle_head_sha256=self.merkle_chain.head_hash(),
            )

        # Verify Tier-0 AST allowlist on synthesized patch
        ast_ok, ast_reason = verify_ast_allowlist(
            synth_res.source,
            allow_hashlib=spec.allow_hashlib,
            allowed_skill_names=synth_res.used_skills,
        )
        if not ast_ok:
            blk = self.merkle_chain.append(
                "SELF_MOD_ROLLBACK",
                {"target": str(path), "fn_name": fn_name, "reason": f"ast_gate_failed:{ast_reason}"},
            )
            return EvolutionResult(
                promoted=False,
                rolled_back=True,
                target_file=str(path),
                fn_name=fn_name,
                reason=f"ast_gate_failed:{ast_reason}",
                new_source=synth_res.source,
                ast_sha256=synth_res.ast_sha256,
                receipt_sha256=blk.block_hash,
                merkle_head_sha256=self.merkle_chain.head_hash(),
            )

        # Splice into module AST
        new_fn_node = ast.parse(synth_res.source).body[0]
        patched_tree = copy.deepcopy(mod_tree)
        patched_tree.body[target_idx] = new_fn_node
        ast.fix_missing_locations(patched_tree)
        patched_module_src = ast.unparse(patched_tree) + "\n"

        # Sandbox & metamorphic verification
        sandbox_ok, sandbox_reason = self._run_module_sandbox(
            patched_module_src, spec, metamorphic_checks
        )
        if not sandbox_ok:
            blk = self.merkle_chain.append(
                "SELF_MOD_ROLLBACK",
                {
                    "target": str(path),
                    "fn_name": fn_name,
                    "orig_sha256": orig_sha,
                    "reason": sandbox_reason,
                },
            )
            return EvolutionResult(
                promoted=False,
                rolled_back=True,
                target_file=str(path),
                fn_name=fn_name,
                reason=sandbox_reason,
                new_source=synth_res.source,
                ast_sha256=synth_res.ast_sha256,
                receipt_sha256=blk.block_hash,
                merkle_head_sha256=self.merkle_chain.head_hash(),
            )

        # Atomic promotion (tempfile + os.replace)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(path.parent),
            prefix=".selfmod_tmp_",
            suffix=".py",
            delete=False,
        ) as tf:
            tf.write(patched_module_src)
            tmp_path = tf.name
        os.replace(tmp_path, path)

        new_sha = _sha256_str(patched_module_src)
        blk = self.merkle_chain.append(
            "SELF_MOD_PROMOTED",
            {
                "target": str(path),
                "fn_name": fn_name,
                "orig_sha256": orig_sha,
                "new_sha256": new_sha,
                "ast_sha256": synth_res.ast_sha256,
            },
        )
        return EvolutionResult(
            promoted=True,
            rolled_back=False,
            target_file=str(path),
            fn_name=fn_name,
            reason="ATOMIC_PROMOTION_OK",
            new_source=synth_res.source,
            ast_sha256=synth_res.ast_sha256,
            receipt_sha256=blk.block_hash,
            merkle_head_sha256=self.merkle_chain.head_hash(),
        )


# ---------------------------------------------------------------------------
# Built-in Preset Synthesis Specs (NO reference solutions, only I/O specs)
# ---------------------------------------------------------------------------

PRESET_SPECS: Dict[str, SynthesisSpec] = {
    "sum_even_squares": SynthesisSpec(
        name="sum_even_squares",
        arg_names=("nums",),
        arg_types=("list[int]",),
        return_type="int",
        io_examples=(
            (([1, 2, 3, 4],), 20),
            (([2, 4, 6],), 56),
            (([1, 3, 5],), 0),
            (([],), 0),
            (([-2, 0, 3],), 4),
        ),
    ),
    "dot_product": SynthesisSpec(
        name="dot_product",
        arg_names=("a", "b"),
        arg_types=("list[int]", "list[int]"),
        return_type="int",
        io_examples=(
            (([1, 2, 3], [4, 5, 6]), 32),
            (([2, -1], [3, 4]), 2),
            (([], []), 0),
            (([0, 5], [10, 2]), 10),
        ),
    ),
    "clamp_and_sum": SynthesisSpec(
        name="clamp_and_sum",
        arg_names=("vals", "lo", "hi"),
        arg_types=("list[int]", "int", "int"),
        return_type="int",
        io_examples=(
            (([1, 5, 10], 2, 8), 15),
            (([-5, 0, 3, 12], 0, 5), 8),
            (([], 0, 10), 0),
            (([4, 4, 4], 1, 3), 9),
        ),
    ),
    "count_above_mean": SynthesisSpec(
        name="count_above_mean",
        arg_names=("vals",),
        arg_types=("list[int]",),
        return_type="int",
        io_examples=(
            (([1, 2, 3, 4, 5],), 2),
            (([10, 10, 10],), 0),
            (([1, 100],), 1),
            (([],), 0),
            (([10, 20, 30, 40],), 2),
            (([100, 100, 200],), 1),
        ),
    ),
}
