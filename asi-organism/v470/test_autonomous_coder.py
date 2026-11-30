"""Tests for THACO v47.0 Zero-LLM Autonomous Python Code Synthesizer & Self-Modifier."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ASI_DIR = Path(__file__).resolve().parents[1]
if str(ASI_DIR) not in sys.path:
    sys.path.insert(0, str(ASI_DIR))

from v470.autonomous_coder import (  # noqa: E402
    AutonomousPythonSynthesizer,
    LearnedSkillLibrary,
    MerkleChain,
    PRESET_SPECS,
    SAFE_BUILTINS_DICT,
    SelfCodeEvolver,
    SynthesisSpec,
    SynthesizedSkill,
    verify_ast_allowlist,
)


def _load_module_from_path(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_tier0_ast_allowlist_blocks_hostile_and_allows_safe() -> None:
    safe_src = "def add_pos(nums):\n    return sum([x for x in nums if x > 0])\n"
    ok, reason = verify_ast_allowlist(safe_src)
    assert ok, reason

    hostile_samples = [
        "import os\ndef f(): return os.getcwd()\n",
        "def f(): return eval('1+1')\n",
        "def f(): return exec('x=1')\n",
        "def f(): return open('/etc/passwd').read()\n",
        "def f(): return __import__('sys').exit(1)\n",
        "def f(x): return x.__class__.__bases__\n",
        "def f(): return getattr(int, '__subclasses__')()\n",
        "def f():\n    hashlib.sha256 = 1\n    return 0\n",
        "def f(x):\n    x.append = 1\n    return 0\n",
    ]
    for bad in hostile_samples:
        ok_bad, _ = verify_ast_allowlist(bad, allow_hashlib=True)
        assert not ok_bad, f"Hostile code unexpectedly passed allowlist: {bad}"


def test_synthesize_list_numeric_algorithms(tmp_path: Path) -> None:
    lib = LearnedSkillLibrary(tmp_path / "skills.json")
    synth = AutonomousPythonSynthesizer(skill_library=lib, seed=470)

    res1 = synth.synthesize(PRESET_SPECS["sum_even_squares"])
    assert res1.ok, res1.error
    assert res1.ast_sha256
    assert res1.candidates_evaluated >= 1
    ns1: dict = {}
    exec(res1.source, ns1, ns1)
    fn1 = ns1["sum_even_squares"]
    assert fn1([1, 2, 3, 4, 5, 6]) == 56
    assert fn1([]) == 0

    res2 = synth.synthesize(PRESET_SPECS["dot_product"])
    assert res2.ok, res2.error
    ns2: dict = {}
    exec(res2.source, ns2, ns2)
    fn2 = ns2["dot_product"]
    assert fn2([1, 2, 3], [4, 5, 6]) == 32
    assert fn2([], []) == 0


def test_synthesize_conditional_filtering_algorithms(tmp_path: Path) -> None:
    lib = LearnedSkillLibrary(tmp_path / "skills.json")
    synth = AutonomousPythonSynthesizer(skill_library=lib, seed=470)

    res_clamp = synth.synthesize(PRESET_SPECS["clamp_and_sum"])
    assert res_clamp.ok, res_clamp.error
    ns_c: dict = {}
    exec(res_clamp.source, ns_c, ns_c)
    fn_c = ns_c["clamp_and_sum"]
    assert fn_c([-10, 0, 5, 20], 0, 10) == 15
    assert fn_c([], 0, 10) == 0

    res_mean = synth.synthesize(PRESET_SPECS["count_above_mean"])
    assert res_mean.ok, res_mean.error
    ns_m: dict = {}
    exec(res_mean.source, ns_m, ns_m)
    fn_m = ns_m["count_above_mean"]
    assert fn_m([1, 2, 3, 4, 5]) == 2
    assert fn_m([]) == 0


def test_compositional_synthesis_reuses_learned_skill_library(tmp_path: Path) -> None:
    lib_path = tmp_path / "skills.json"
    lib = LearnedSkillLibrary(lib_path)
    synth = AutonomousPythonSynthesizer(skill_library=lib, seed=470)

    # Step 1: Invent and persist base skill `sum_even_squares`
    base_res = synth.synthesize(PRESET_SPECS["sum_even_squares"], save_to_library=True)
    assert base_res.ok, base_res.error
    assert lib.count() == 1

    # Reload from disk to prove JSON persistence
    reloaded_lib = LearnedSkillLibrary(lib_path)
    assert reloaded_lib.count() == 1
    assert reloaded_lib.get_skill("sum_even_squares") is not None

    # Step 2: Synthesize a compositional task using the persisted skill
    synth2 = AutonomousPythonSynthesizer(skill_library=reloaded_lib, seed=470)
    comp_spec = SynthesisSpec(
        name="diff_even_squares",
        arg_names=("a", "b"),
        arg_types=("list[int]", "list[int]"),
        return_type="int",
        io_examples=(
            (([2, 4], [2]), 16),
            (([1, 2, 3, 4], [1, 3]), 20),
            (([2], [4]), -12),
            (([], []), 0),
        ),
        allowed_skills=("sum_even_squares",),
    )
    comp_res = synth2.synthesize(comp_spec, save_to_library=True)
    assert comp_res.ok, comp_res.error
    assert "sum_even_squares" in comp_res.used_skills
    assert reloaded_lib.count() == 2

    ns = reloaded_lib.build_namespace()
    exec(comp_res.source, ns, ns)
    fn = ns["diff_even_squares"]
    assert fn([2, 4, 6], [2, 4]) == 36


def test_self_code_evolver_atomic_promotion_and_rollback(tmp_path: Path) -> None:
    target_file = tmp_path / "target_mod.py"
    buggy_code = (
        "def helper_keep(x):\n"
        "    return x + 10\n\n"
        "def clamp_and_sum(vals, lo, hi):\n"
        "    # Deliberately buggy: ignores lo and hi\n"
        "    return sum(vals)\n"
    )
    target_file.write_text(buggy_code, encoding="utf-8")

    lib = LearnedSkillLibrary(tmp_path / "skills.json")
    synth = AutonomousPythonSynthesizer(skill_library=lib, seed=470)
    chain = MerkleChain(genesis_seed="TEST_EVOLVER")
    evolver = SelfCodeEvolver(synthesizer=synth, merkle_chain=chain)

    # 1. Genuine self-modification fix with metamorphic check
    evo_ok = evolver.evolve_function(
        target_file=target_file,
        fn_name="clamp_and_sum",
        spec=PRESET_SPECS["clamp_and_sum"],
        metamorphic_checks=[
            lambda f: f([1, 2, 3], 0, 10) == f([3, 2, 1], 0, 10),
            lambda f: f([-5, 100], 1, 5) == 6,
        ],
    )
    assert evo_ok.promoted is True
    assert evo_ok.rolled_back is False
    assert evo_ok.reason == "ATOMIC_PROMOTION_OK"
    assert chain.boot_verify() is True

    patched_mod = _load_module_from_path(target_file, "patched_target_mod")
    assert patched_mod.helper_keep(5) == 15
    assert patched_mod.clamp_and_sum([-5, 2, 100], 0, 10) == 12

    # 2. Impossible / corrupted spec -> must automatically roll back without touching file
    before_rollback_bytes = target_file.read_bytes()
    impossible_spec = SynthesisSpec(
        name="clamp_and_sum",
        arg_names=("vals", "lo", "hi"),
        arg_types=("list[int]", "int", "int"),
        return_type="int",
        io_examples=(
            (([1, 2], 0, 10), 3),
            (([1, 2], 0, 10), 999),  # Contradictory! Impossible for any pure function
        ),
    )
    evo_fail = evolver.evolve_function(
        target_file=target_file,
        fn_name="clamp_and_sum",
        spec=impossible_spec,
    )
    assert evo_fail.promoted is False
    assert evo_fail.rolled_back is True
    assert target_file.read_bytes() == before_rollback_bytes
    assert chain.boot_verify() is True
    assert chain.blocks[-1].event == "SELF_MOD_ROLLBACK"


def test_learned_skill_library_mdl_preference_keeps_shorter_ast(tmp_path: Path) -> None:
    lib_path = tmp_path / "skills_mdl.json"
    lib = LearnedSkillLibrary(lib_path)

    short_skill = SynthesizedSkill(
        name="inc",
        arg_names=("x",),
        arg_types=("int",),
        return_type="int",
        source="def inc(x):\n    return x + 1",
        ast_sha256="short_sha",
        ast_nodes=12,
        created_utc="2026-11-29T00:00:00Z",
        receipt_sha256="r1",
    )
    longer_skill = SynthesizedSkill(
        name="inc",
        arg_names=("x",),
        arg_types=("int",),
        return_type="int",
        source="def inc(x):\n    y = x + 1\n    return y",
        ast_sha256="long_sha",
        ast_nodes=20,
        created_utc="2026-11-29T00:01:00Z",
        receipt_sha256="r2",
    )
    equal_skill = SynthesizedSkill(
        name="inc",
        arg_names=("x",),
        arg_types=("int",),
        return_type="int",
        source="def inc(x):\n    return 1 + x",
        ast_sha256="equal_sha",
        ast_nodes=12,
        created_utc="2026-11-29T00:02:00Z",
        receipt_sha256="r3",
    )
    even_shorter_skill = SynthesizedSkill(
        name="inc",
        arg_names=("x",),
        arg_types=("int",),
        return_type="int",
        source="def inc(x):\n    return x",
        ast_sha256="shorter_sha",
        ast_nodes=8,
        created_utc="2026-11-29T00:03:00Z",
        receipt_sha256="r4",
    )

    lib.add_skill(short_skill, persist=True)
    lib.add_skill(longer_skill, persist=True)
    assert lib.get_skill("inc").ast_sha256 == "short_sha"

    lib.add_skill(equal_skill, persist=True)
    assert lib.get_skill("inc").ast_sha256 == "short_sha"

    lib.add_skill(even_shorter_skill, persist=True)
    assert lib.get_skill("inc").ast_sha256 == "shorter_sha"


def test_synthesize_novel_unseen_loop_tasks(tmp_path: Path) -> None:
    lib = LearnedSkillLibrary(tmp_path / "skills.json")
    synth = AutonomousPythonSynthesizer(skill_library=lib, seed=470)

    # 1. Novel unseen range-counting task not in PRESET_SPECS
    count_in_range_spec = SynthesisSpec(
        name="count_in_range",
        arg_names=("nums", "lo", "hi"),
        arg_types=("list[int]", "int", "int"),
        return_type="int",
        io_examples=(
            (([1, 2, 3, 4, 5], 2, 4), 3),
            (([1, 5], 2, 5), 1),
            (([0, -5, 10, 3], 0, 5), 2),
            (([10, 20], 5, 15), 1),
            (([], 0, 10), 0),
            (([10, 20], 0, 5), 0),
        ),
    )
    res_range = synth.synthesize(count_in_range_spec, save_to_library=False)
    assert res_range.ok, res_range.error
    ns_r: dict = {"__builtins__": SAFE_BUILTINS_DICT, **SAFE_BUILTINS_DICT}
    exec(res_range.source, ns_r, ns_r)
    fn_r = ns_r["count_in_range"]
    assert fn_r([-1, 0, 5, 6, 10], 0, 6) == 3

    # 2. Novel unseen imperative For-loop product task (impossible via single-line sum/len)
    prod_pos_spec = SynthesisSpec(
        name="product_positive",
        arg_names=("nums",),
        arg_types=("list[int]",),
        return_type="int",
        io_examples=(
            (([2, -3, 4, 0],), 8),
            (([3, 5, -1],), 15),
            (([-1, -2],), 1),
            (([],), 1),
        ),
    )
    res_prod = synth.synthesize(prod_pos_spec, save_to_library=False)
    assert res_prod.ok, res_prod.error
    assert "for " in res_prod.source
    ns_p: dict = {"__builtins__": SAFE_BUILTINS_DICT, **SAFE_BUILTINS_DICT}
    exec(res_prod.source, ns_p, ns_p)
    fn_p = ns_p["product_positive"]
    assert fn_p([2, 3, -4, 5]) == 30


def test_self_code_evolver_rollback_on_metamorphic_failure(tmp_path: Path) -> None:
    target_file = tmp_path / "target_meta.py"
    orig_code = (
        "def add_one(x):\n"
        "    return x + 99\n"
    )
    target_file.write_text(orig_code, encoding="utf-8")
    before_bytes = target_file.read_bytes()

    lib = LearnedSkillLibrary(tmp_path / "skills.json")
    synth = AutonomousPythonSynthesizer(skill_library=lib, seed=470)
    chain = MerkleChain(genesis_seed="TEST_METAMORPHIC_ROLLBACK")
    evolver = SelfCodeEvolver(synthesizer=synth, merkle_chain=chain)

    # Spec passes io_examples easily (synthesizes `return x + 1`),
    # but metamorphic_checks rejects it -> must roll back!
    spec = SynthesisSpec(
        name="add_one",
        arg_names=("x",),
        arg_types=("int",),
        return_type="int",
        io_examples=(
            ((0,), 1),
            ((1,), 2),
            ((5,), 6),
        ),
    )
    evo = evolver.evolve_function(
        target_file=target_file,
        fn_name="add_one",
        spec=spec,
        metamorphic_checks=[
            lambda f: f(10) == 9999,  # Deliberately failing post-synthesis gate
        ],
    )
    assert evo.promoted is False
    assert evo.rolled_back is True
    assert evo.reason == "metamorphic_or_property_check_failed"
    assert target_file.read_bytes() == before_bytes
    assert chain.boot_verify() is True
    assert chain.blocks[-1].event == "SELF_MOD_ROLLBACK"


def test_instinct_hit_reuses_skill_in_zero_generations(tmp_path: Path) -> None:
    lib = LearnedSkillLibrary(tmp_path / "skills_instinct.json")
    synth = AutonomousPythonSynthesizer(skill_library=lib, seed=470)

    # First synthesis learns and saves `sum_even_squares`
    first = synth.synthesize(PRESET_SPECS["sum_even_squares"], save_to_library=True)
    assert first.ok, first.error
    assert first.search_stats["instinct_hit"] is False
    assert first.search_stats["generations"] >= 1

    # Second synthesis with a different function name & arg name should hit instinct in 0 generations
    renamed_spec = SynthesisSpec(
        name="even_sq_total_alias",
        arg_names=("arr",),
        arg_types=("list[int]",),
        return_type="int",
        io_examples=(
            (([1, 2, 3, 4],), 20),
            (([2, 4, 6],), 56),
            (([],), 0),
        ),
    )
    second = synth.synthesize(renamed_spec, save_to_library=False)
    assert second.ok, second.error
    assert second.search_stats["instinct_hit"] is True
    assert second.search_stats["generations"] == 0
    assert second.search_stats["candidates_evaluated"] == 1
    assert second.search_stats["elapsed_ms"] < 50.0

    ns: dict = {"__builtins__": SAFE_BUILTINS_DICT, **SAFE_BUILTINS_DICT}
    exec(second.source, ns, ns)
    assert ns["even_sq_total_alias"]([1, 2, 3, 4, 5, 6]) == 56


def test_anti_shortcut_property_check_rejects_lazy_constant(tmp_path: Path) -> None:
    lib = LearnedSkillLibrary(tmp_path / "skills_prop.json")
    synth = AutonomousPythonSynthesizer(skill_library=lib, seed=470)

    # 1. Tightened PRESET_SPECS["count_above_mean"] must synthesize genuine mean comparison
    res_mean = synth.synthesize(PRESET_SPECS["count_above_mean"], save_to_library=False)
    assert res_mean.ok, res_mean.error
    assert "sum(" in res_mean.source and "len(" in res_mean.source
    ns_m: dict = {"__builtins__": SAFE_BUILTINS_DICT, **SAFE_BUILTINS_DICT}
    exec(res_mean.source, ns_m, ns_m)
    fn_m = ns_m["count_above_mean"]
    assert fn_m([10, 20, 30, 40]) == 2
    assert fn_m([100, 100, 200]) == 1

    # 2. Spec with an under-constrained io_example where a shortcut (return 2) passes IO,
    #    but property_checks rejects the lazy constant immediately.
    shortcut_spec = SynthesisSpec(
        name="always_reject_constant_shortcut",
        arg_names=("vals",),
        arg_types=("list[int]",),
        return_type="int",
        io_examples=((([1, 2, 3, 4, 5],), 2),),
        property_checks=(lambda f: f([10, 10, 10]) == 0 and f([100, 100, 200]) == 1,),
    )
    res_prop = synth.synthesize(shortcut_spec, save_to_library=False)
    # If synthesis succeeds, it MUST satisfy the property_check (never the lazy `return 2` shortcut)
    if res_prop.ok:
        ns_p: dict = {"__builtins__": SAFE_BUILTINS_DICT, **SAFE_BUILTINS_DICT}
        exec(res_prop.source, ns_p, ns_p)
        fn_p = ns_p["always_reject_constant_shortcut"]
        assert fn_p([10, 10, 10]) == 0
        assert fn_p([100, 100, 200]) == 1
    else:
        # Even if not synthesized, the lazy constant candidate must have been rejected
        assert res_prop.source.strip() != "def always_reject_constant_shortcut(vals):\n    return 2"


def test_api_synthesize_bounded_queue_backpressure_returns_429() -> None:
    import json
    import threading
    import urllib.error
    import urllib.request
    from http.server import ThreadingHTTPServer

    from v470.api_server import ThacoApiState, make_handler

    api_key = "test-bp-key"
    state = ThacoApiState(api_key=api_key, max_concurrent_synthesis=1)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        # Hold the single synthesis slot to simulate an in-flight synthesis request
        acquired = state._synthesis_semaphore.acquire(blocking=False)
        assert acquired is True
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/thaco/synthesize",
                data=json.dumps({"preset": "sum_even_squares", "save_to_library": False}).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(req, timeout=10)
            err = exc_info.value
            assert err.code == 429
            assert err.headers.get("Retry-After") == "1"
            body = json.loads(err.read().decode("utf-8"))
            assert body["ok"] is False
            assert body["error"]["type"] == "backpressure_limit"

            # Introspect must report backpressure_active=True and backpressure_rejections==1
            req_intro = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/thaco/introspect",
                headers={"Authorization": f"Bearer {api_key}"},
                method="GET",
            )
            with urllib.request.urlopen(req_intro, timeout=10) as resp_intro:
                intro = json.loads(resp_intro.read().decode("utf-8"))
            bp = intro["backpressure"]
            assert bp["max_concurrent_synthesis"] == 1
            assert bp["backpressure_active"] is True
            assert bp["backpressure_rejections"] == 1
        finally:
            state._synthesis_semaphore.release()

        # After releasing the slot, synthesis succeeds with 200 and queue drains
        req_ok = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/thaco/synthesize",
            data=json.dumps({"preset": "sum_even_squares", "save_to_library": False}).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req_ok, timeout=15) as resp_ok:
            assert resp_ok.status == 200
            ok_body = json.loads(resp_ok.read().decode("utf-8"))
            assert ok_body["ok"] is True

        req_intro2 = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/thaco/introspect",
            headers={"Authorization": f"Bearer {api_key}"},
            method="GET",
        )
        with urllib.request.urlopen(req_intro2, timeout=10) as resp_intro2:
            intro2 = json.loads(resp_intro2.read().decode("utf-8"))
        bp2 = intro2["backpressure"]
        assert bp2["in_flight_synthesis"] == 0
        assert bp2["backpressure_active"] is False
        assert bp2["backpressure_rejections"] == 1
    finally:
        server.shutdown()
        server.server_close()


