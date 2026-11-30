"""Tests for THACO v47.0 Mathematical Self-Model & API/Introspect Integration."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

ASI_DIR = Path(__file__).resolve().parents[1]
if str(ASI_DIR) not in sys.path:
    sys.path.insert(0, str(ASI_DIR))

from v470.api_server import ThacoApiState, make_handler  # noqa: E402
from v470.mathematical_self_model import (  # noqa: E402
    DEFAULT_EQUILIBRIUM,
    InternalState,
    MathematicalSelfModel,
    SubsystemSignal,
    sparse_activation_probe,
)


def test_equilibrium_low_free_energy_shallow_nominal() -> None:
    model = MathematicalSelfModel()
    step = model.step(DEFAULT_EQUILIBRIUM)
    assert step.free_energy < 1e-6
    assert step.kl_equilibrium < 1e-6
    assert step.prediction_error < 1e-6
    assert step.normalized_drive < 0.01
    assert step.loop_budget["regime"] == "shallow_fast"
    assert step.directive == "nominal_continue"


def test_online_predictor_reduces_error_on_stationary_and_perturbed_steps() -> None:
    # 1. Stationary shifted state: error drops to ~0 after adaptation
    model = MathematicalSelfModel()
    shifted = InternalState(
        error_rate=0.25,
        stall_ratio=0.10,
        normalized_latency=0.40,
        artifact_completeness=0.80,
        skill_reuse_rate=0.60,
    )
    first = model.step(shifted)
    later = model.step(shifted)
    for _ in range(15):
        later = model.step(shifted)
    assert first.prediction_error > 0.1
    assert later.prediction_error < first.prediction_error
    assert later.prediction_error < 1e-3

    # 2. Periodic / perturbed trajectory: LMS learns dynamics and reduces eps_t
    model_dyn = MathematicalSelfModel(learning_rate=0.45)
    s_a = InternalState(0.10, 0.05, 0.20, 0.95, 0.40)
    s_b = InternalState(0.30, 0.15, 0.35, 0.85, 0.55)
    initial_errs = []
    final_errs = []
    for i in range(40):
        st = s_a if (i % 2 == 0) else s_b
        res = model_dyn.step(st)
        if i in (2, 3):
            initial_errs.append(res.prediction_error)
        if i >= 36:
            final_errs.append(res.prediction_error)
    assert sum(final_errs) / len(final_errs) < sum(initial_errs) / len(initial_errs)


def test_high_error_stall_drives_deep_deliberative_and_trigger_pivot() -> None:
    model = MathematicalSelfModel()
    perturbed = InternalState(
        error_rate=0.92,
        stall_ratio=0.88,
        normalized_latency=0.90,
        artifact_completeness=0.20,
        skill_reuse_rate=0.05,
    )
    step = model.step(perturbed)
    assert step.free_energy > 2.0
    assert step.normalized_drive >= 0.65
    assert step.loop_budget["regime"] == "deep_deliberative"
    assert step.directive == "trigger_pivot"


def test_global_workspace_selects_highest_salience_subsystem() -> None:
    model = MathematicalSelfModel()
    signals = [
        SubsystemSignal("TCB-Gate", 0.31, summary="tcb_ok"),
        SubsystemSignal("LoopGovernor", 0.94, summary="stall_detected"),
        SubsystemSignal("AutonomousCoder", 0.42, summary="skills_ready"),
        SubsystemSignal("Capabilities", 0.18, summary="artifacts_ok"),
    ]
    step = model.step(DEFAULT_EQUILIBRIUM, signals=signals)
    assert step.workspace_broadcast.winner == "LoopGovernor"
    assert step.workspace_broadcast.salience == 0.94

    signals_2 = [
        SubsystemSignal("TCB-Gate", 0.88, summary="ast_reject"),
        SubsystemSignal("LoopGovernor", 0.20, summary="ok"),
        SubsystemSignal("AutonomousCoder", 0.55, summary="synth"),
        SubsystemSignal("Capabilities", 0.10, summary="ok"),
    ]
    step_2 = model.step(DEFAULT_EQUILIBRIUM, signals=signals_2)
    assert step_2.workspace_broadcast.winner == "TCB-Gate"


def test_phi_proxy_reflects_coupled_vs_constant_and_decoupled_trajectories() -> None:
    # Constant trajectory -> phi_proxy == 0.0
    m_const = MathematicalSelfModel()
    for _ in range(10):
        res_const = m_const.step(DEFAULT_EQUILIBRIUM)
    assert 0.0 <= res_const.phi_proxy <= 1.0
    assert res_const.phi_proxy == 0.0

    # Decoupled (only 1 dimension varies) -> phi_proxy == 0.0
    m_decoupled = MathematicalSelfModel()
    for i in range(10):
        res_dec = m_decoupled.step(
            InternalState(
                error_rate=0.1 * i,
                stall_ratio=0.02,
                normalized_latency=0.10,
                artifact_completeness=1.00,
                skill_reuse_rate=0.50,
            )
        )
    assert 0.0 <= res_dec.phi_proxy <= 1.0
    assert res_dec.phi_proxy == 0.0

    # Strongly coupled trajectory (all 5 dimensions co-vary linearly) -> phi_proxy near 1.0
    m_coupled = MathematicalSelfModel()
    for i in range(20):
        t = (i + 1) / 20.0
        res_coupled = m_coupled.step(
            InternalState(
                error_rate=0.8 * t,
                stall_ratio=0.7 * t,
                normalized_latency=0.9 * t,
                artifact_completeness=1.0 - 0.6 * t,
                skill_reuse_rate=1.0 - 0.5 * t,
            )
        )
    assert 0.0 <= res_coupled.phi_proxy <= 1.0
    assert res_coupled.phi_proxy > 0.90


def test_api_server_introspect_exposes_mathematical_self_model_and_stdlib_boot() -> None:
    # 1. Verify zero external deps (numpy blocked) STDLIB_BOOT_OK
    probe = (
        "import sys; sys.modules['numpy'] = None; "
        "import v470.mathematical_self_model, v470.api_server; "
        "print('STDLIB_BOOT_OK')"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ASI_DIR)
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert "STDLIB_BOOT_OK" in proc.stdout

    # 2. Spin up ThreadingHTTPServer on ephemeral port, hit /v1/thaco/discuss then /v1/thaco/introspect
    api_key = "test-msm-key"
    state = ThacoApiState(api_key=api_key)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        req_discuss = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/thaco/discuss",
            data=json.dumps({"topic": "Check self-model homeostasis", "session_id": "test-msm"}).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req_discuss, timeout=10) as resp:
            assert resp.status == 200

        req_intro = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/thaco/introspect?session_id=test-msm",
            headers={"Authorization": f"Bearer {api_key}"},
            method="GET",
        )
        with urllib.request.urlopen(req_intro, timeout=10) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))

        assert "mathematical_self_model" in data
        msm = data["mathematical_self_model"]
        for key in (
            "free_energy",
            "prediction_error",
            "kl_equilibrium",
            "normalized_drive",
            "phi_proxy",
            "workspace_winner",
            "directive",
            "predicted_next",
        ):
            assert key in msm, f"Missing key {key} in mathematical_self_model"
        assert msm["step_index"] >= 1
        assert 0.0 <= msm["phi_proxy"] <= 1.0
    finally:
        server.shutdown()
        server.server_close()


def test_sparse_activation_probe_healthy_vs_collapsed_and_lora_moe_hook() -> None:
    # 1. Healthy sparse activation vector: 4 active units out of 16
    healthy = [0.0] * 12 + [1.2, 0.8, 0.5, 0.2]
    res_healthy = sparse_activation_probe(healthy, top_k=4)
    assert res_healthy["collapsed"] is False
    assert res_healthy["anomaly_score"] < 0.25
    assert res_healthy["l1_l2_sparsity"] > 0.5
    assert res_healthy["top_k_concentration"] == 1.0
    assert 0.7 <= res_healthy["dead_ratio"] <= 0.8

    # 2. All-dead zero vector -> collapsed=True, dead_ratio=1.0, anomaly_score=1.0
    dead = [0.0] * 16
    res_dead = sparse_activation_probe(dead, top_k=4)
    assert res_dead["collapsed"] is True
    assert res_dead["dead_ratio"] == 1.0
    assert res_dead["anomaly_score"] == 1.0

    # 3. Saturated constant vector -> collapsed=True, low sparsity, anomaly_score=1.0
    saturated = [5.0] * 16
    res_sat = sparse_activation_probe(saturated, top_k=4)
    assert res_sat["collapsed"] is True
    assert res_sat["l1_l2_sparsity"] == 0.0
    assert res_sat["anomaly_score"] == 1.0

    # 4. LoRAMoENet.probe_hidden(x) runs without modifying weights
    import numpy as np
    from v400.lora_moe import LoRAMoENet

    net = LoRAMoENet(seed=400)
    before_sha = net.W_0_sha256
    before_wg = net.W_g.copy()
    x = np.random.default_rng(7).standard_normal((1, net.d_model)).astype(np.float32)
    probe = net.probe_hidden(x, top_k=4)
    assert net.verify_base_frozen() is True
    assert net.W_0_sha256 == before_sha
    assert np.array_equal(net.W_g, before_wg)
    for k in ("l1_l2_sparsity", "top_k_concentration", "dead_ratio", "collapsed", "anomaly_score"):
        assert k in probe
    assert 0.0 <= float(probe["anomaly_score"]) <= 1.0

