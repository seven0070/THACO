#!/usr/bin/env python3
"""THACO-Only (No Teacher Model) Kaggle Verification Kernel.

Executes a 4-step empirical verification pipeline on Kaggle CPU/GPU with zero
external teacher LLM downloads:
  Step 1 (`step1_preflight`): Hardware pre-flight telemetry (nproc, free -g, df -h, nvidia-smi, on_kaggle, python_version).
  Step 2 (`step2_clone_and_build`): Clone THACO + llm.asm (--depth 1), install nasm if missing,
         build llm.asm if Makefile/CMakeLists.txt exists, and run `python3 -m v400.runner --run-all`
         to generate `v400/checkpoints/v400_lora_moe_joint.npz`.
  Step 3 (`step3_thaco_only_suite`): Run `python3 -m v460.runner --run-all`, `python3 -m v470.runner --run-all`
         (offline TCB/governor/hostile-rejection checks without any teacher endpoint), and `pytest`
         across `asi-organism` (ignoring `v360/test_v360.py`).
  Step 4 (`step4_signed_report`): Write `/kaggle/working/thaco_only_kaggle_report.json`
         (or `work_dir / "thaco_only_kaggle_report.json"`) with `report_sha256` over the canonical
         JSON payload, and print a clean summary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


def run_cmd(
    cmd: List[str] | str,
    cwd: Optional[str] = None,
    timeout: int = 180,
    env: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    shell = isinstance(cmd, str)
    try:
        p = subprocess.run(
            cmd,
            cwd=cwd,
            shell=shell,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
        return {
            "ok": p.returncode == 0,
            "returncode": p.returncode,
            "elapsed_s": round(time.monotonic() - t0, 3),
            "stdout": p.stdout[-6000:],
            "stderr": p.stderr[-3000:],
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "ok": False,
            "returncode": -1,
            "elapsed_s": round(time.monotonic() - t0, 3),
            "stdout": (exc.stdout or "")[-3000:] if isinstance(exc.stdout, str) else "",
            "stderr": f"TIMEOUT after {timeout}s",
        }
    except Exception as exc:
        return {
            "ok": False,
            "returncode": -2,
            "elapsed_s": round(time.monotonic() - t0, 3),
            "stdout": "",
            "stderr": str(exc),
        }


def step1_preflight() -> Dict[str, Any]:
    print("[Step 1] Hardware Pre-Flight Telemetry...", flush=True)
    nproc_res = run_cmd(["nproc"], timeout=10)
    free_res = run_cmd(["free", "-g"], timeout=10)
    df_res = run_cmd(["df", "-h", ".", "/tmp"], timeout=10)
    nv_res = run_cmd(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,memory.free,driver_version",
            "--format=csv,noheader",
        ],
        timeout=10,
    )

    gpus: List[Dict[str, Any]] = []
    if nv_res["ok"]:
        for line in nv_res["stdout"].strip().splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) >= 4:
                gpus.append(
                    {
                        "index": parts[0],
                        "name": parts[1],
                        "memory_total": parts[2],
                        "memory_free": parts[3],
                        "driver": parts[4] if len(parts) > 4 else "",
                    }
                )

    ram_gb = None
    for line in free_res["stdout"].splitlines():
        if line.startswith("Mem:"):
            cols = line.split()
            if len(cols) >= 2 and cols[1].isdigit():
                ram_gb = int(cols[1])

    cpu_cores = (
        int(nproc_res["stdout"].strip())
        if nproc_res["ok"] and nproc_res["stdout"].strip().isdigit()
        else os.cpu_count()
    )
    info = {
        "cpu_cores": cpu_cores,
        "ram_gb": ram_gb,
        "gpu_count": len(gpus),
        "gpus": gpus,
        "free_g": free_res["stdout"].strip(),
        "df_h": df_res["stdout"].strip(),
        "on_kaggle": Path("/kaggle/working").exists(),
        "python_version": sys.version.split()[0],
    }
    print(
        f"  CPUs={info['cpu_cores']} RAM={info['ram_gb']}GB "
        f"GPUs={info['gpu_count']} on_kaggle={info['on_kaggle']} "
        f"python={info['python_version']}",
        flush=True,
    )
    return info


def _find_executables(root: Path, names: List[str]) -> Dict[str, Optional[str]]:
    found: Dict[str, Optional[str]] = {n: None for n in names}
    if not root.exists():
        return found
    for name in names:
        for p in root.rglob(name):
            if p.is_file() and os.access(p, os.X_OK):
                found[name] = str(p)
                break
    return found


def step2_clone_and_build(work_dir: Path, dry_run: bool) -> Dict[str, Any]:
    print("[Step 2] Clone THACO + llm.asm, Build & Generate v400 Checkpoint...", flush=True)
    if dry_run:
        return {
            "status": "dry_run_skipped",
            "work_dir": str(work_dir),
            "thaco_cloned": False,
            "llmasm_cloned": False,
            "nasm_available": shutil.which("nasm") is not None,
            "llmasm_build": {"status": "dry_run_skipped"},
            "v400_runner": {"status": "dry_run_skipped"},
        }

    thaco_dir = work_dir / "THACO"
    llmasm_dir = work_dir / "llm.asm"

    if not thaco_dir.exists():
        c1 = run_cmd(
            ["git", "clone", "--depth", "1", "https://github.com/seven0070/THACO.git", str(thaco_dir)],
            timeout=120,
        )
    else:
        c1 = {"ok": True, "returncode": 0, "elapsed_s": 0.0, "stdout": "already_cloned", "stderr": ""}

    if not llmasm_dir.exists():
        c2 = run_cmd(
            ["git", "clone", "--depth", "1", "https://github.com/alesha-pro/llm.asm.git", str(llmasm_dir)],
            timeout=90,
        )
    else:
        c2 = {"ok": True, "returncode": 0, "elapsed_s": 0.0, "stdout": "already_cloned", "stderr": ""}

    nasm_bin = shutil.which("nasm")
    if not nasm_bin:
        run_cmd("apt-get update -qq && apt-get install -y -qq nasm >/dev/null 2>&1 || true", timeout=60)
        nasm_bin = shutil.which("nasm")

    llmasm_build: Dict[str, Any] = {"status": "skipped_no_build_file", "built_binaries": {}}
    if llmasm_dir.exists():
        makefile = llmasm_dir / "Makefile"
        cmakelists = llmasm_dir / "CMakeLists.txt"
        if makefile.exists():
            jobs = str(max(1, os.cpu_count() or 2))
            bld = run_cmd(["make", f"-j{jobs}"], cwd=str(llmasm_dir), timeout=180)
            llmasm_build = {
                "status": "ok" if bld["ok"] else "error",
                "system": "make",
                "elapsed_s": bld["elapsed_s"],
                "returncode": bld["returncode"],
                "stdout_tail": bld["stdout"][-800:],
                "stderr_tail": bld["stderr"][-400:],
                "built_binaries": _find_executables(llmasm_dir, ["asm-gpt-train", "asm-llm"]),
            }
        elif cmakelists.exists():
            bdir = llmasm_dir / "build"
            bdir.mkdir(parents=True, exist_ok=True)
            cfg = run_cmd(["cmake", ".."], cwd=str(bdir), timeout=90)
            bld = (
                run_cmd(["cmake", "--build", ".", f"-j{max(1, os.cpu_count() or 2)}"], cwd=str(bdir), timeout=180)
                if cfg["ok"]
                else cfg
            )
            llmasm_build = {
                "status": "ok" if bld["ok"] else "error",
                "system": "cmake",
                "elapsed_s": bld["elapsed_s"],
                "returncode": bld["returncode"],
                "stdout_tail": bld["stdout"][-800:],
                "stderr_tail": bld["stderr"][-400:],
                "built_binaries": _find_executables(llmasm_dir, ["asm-gpt-train", "asm-llm"]),
            }

    asi_dir = thaco_dir / "asi-organism"
    v400_ckpt = asi_dir / "v400" / "checkpoints" / "v400_lora_moe_joint.npz"
    v400_info: Dict[str, Any] = {"status": "missing_v400_dir", "checkpoint_exists": False}
    if (asi_dir / "v400").exists():
        v400_res = run_cmd(
            [sys.executable, "-m", "v400.runner", "--run-all"],
            cwd=str(asi_dir),
            timeout=120,
        )
        v400_info = {
            "status": "ok" if v400_res["ok"] else "error",
            "elapsed_s": v400_res["elapsed_s"],
            "returncode": v400_res["returncode"],
            "checkpoint_path": str(v400_ckpt),
            "checkpoint_exists": v400_ckpt.exists(),
            "stdout_tail": v400_res["stdout"][-800:],
            "stderr_tail": v400_res["stderr"][-400:],
        }

    print(
        f"  thaco_clone={c1['ok']} llmasm_clone={c2['ok']} nasm={bool(nasm_bin)} "
        f"llmasm_build={llmasm_build['status']} v400_ckpt={v400_info.get('checkpoint_exists')}",
        flush=True,
    )
    return {
        "status": "ok" if (c1["ok"] and asi_dir.exists()) else "error",
        "work_dir": str(work_dir),
        "thaco_cloned": c1["ok"],
        "llmasm_cloned": c2["ok"],
        "nasm_available": bool(nasm_bin),
        "llmasm_build": llmasm_build,
        "v400_runner": v400_info,
    }


def _parse_v460_output(asi_dir: Path, combined_out: str) -> Dict[str, Optional[Any]]:
    score: Optional[float] = None
    merkle_head: Optional[str] = None

    m_score = re.search(
        r"(?:Master Unified Score|master_unified_score|unified_score|overall_score)[^0-9]*([0-9]+\.[0-9]+)",
        combined_out,
        re.I,
    )
    if m_score:
        score = float(m_score.group(1))

    m_merkle = re.search(
        r"(?:Merkle[^\n]*Head:|Merkle(?:Chain)?\s*(?:head|root)|merkle_head(?:_sha256)?)[^0-9a-fA-F]*([0-9a-fA-F]{12,64})",
        combined_out,
        re.I,
    )
    if m_merkle:
        merkle_head = m_merkle.group(1)

    for cand in sorted(asi_dir.glob("v460/**/*.json")):
        try:
            data = json.loads(cand.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                if score is None:
                    for k in ("master_unified_score", "unified_score", "overall_score"):
                        if isinstance(data.get(k), (int, float)):
                            score = float(data[k])
                            break
                if merkle_head is None:
                    for k in ("merkle_head_sha256", "merkle_head", "merkle_root", "chain_head"):
                        val = data.get(k)
                        if isinstance(val, str) and len(val) >= 12:
                            merkle_head = val
                            break
        except Exception:
            pass

    return {"master_unified_score": score, "merkle_head": merkle_head}


def _parse_pytest_counts(combined_out: str) -> Dict[str, int]:
    counts = {"passed": 0, "failed": 0, "skipped": 0, "errors": 0}
    for key, pattern in (
        ("passed", r"(\d+)\s+passed"),
        ("failed", r"(\d+)\s+failed"),
        ("skipped", r"(\d+)\s+skipped"),
        ("errors", r"(\d+)\s+error"),
    ):
        matches = re.findall(pattern, combined_out)
        if matches:
            counts[key] = int(matches[-1])
    return counts


def step3_thaco_only_suite(work_dir: Path, dry_run: bool) -> Dict[str, Any]:
    print("[Step 3] THACO-Only Suite (v460 + v470 offline + pytest)...", flush=True)
    if dry_run:
        return {
            "status": "dry_run_skipped",
            "v460": {"status": "dry_run_skipped", "master_unified_score": None, "merkle_head": None},
            "v470_offline": {"status": "dry_run_skipped", "all_passed": None},
            "pytest": {"status": "dry_run_skipped", "passed": 0, "failed": 0, "skipped": 0, "elapsed_s": 0.0},
        }

    asi_dir = work_dir / "THACO" / "asi-organism"
    if not asi_dir.exists():
        return {
            "status": "error_asi_organism_missing",
            "v460": {"status": "skipped"},
            "v470_offline": {"status": "skipped"},
            "pytest": {"status": "skipped"},
        }

    # 3a. THACO v46.0 Master Unified Organism
    v460_res = run_cmd([sys.executable, "-m", "v460.runner", "--run-all"], cwd=str(asi_dir), timeout=240)
    v460_parsed = _parse_v460_output(asi_dir, v460_res["stdout"] + "\n" + v460_res["stderr"])
    v460_out: Dict[str, Any] = {
        "status": "ok" if v460_res["ok"] else "error",
        "elapsed_s": v460_res["elapsed_s"],
        "returncode": v460_res["returncode"],
        "master_unified_score": v460_parsed["master_unified_score"],
        "merkle_head": v460_parsed["merkle_head"],
        "stdout_tail": v460_res["stdout"][-1200:],
        "stderr_tail": v460_res["stderr"][-600:],
    }
    print(
        f"  v460 status={v460_out['status']} elapsed={v460_out['elapsed_s']}s "
        f"score={v460_out['master_unified_score']} merkle={v460_out['merkle_head']}",
        flush=True,
    )

    # 3b. THACO v47.0 offline TCB / LoopGovernor / Hostile-Rejection checks (no teacher endpoint)
    v470_res = run_cmd([sys.executable, "-m", "v470.runner", "--run-all"], cwd=str(asi_dir), timeout=180)
    v470_report_data: Dict[str, Any] = {}
    v470_report_path = asi_dir / "v470" / "results" / "v470_report.json"
    if v470_report_path.exists():
        try:
            v470_report_data = json.loads(v470_report_path.read_text(encoding="utf-8"))
        except Exception:
            v470_report_data = {}

    v470_out: Dict[str, Any] = {
        "status": "ok" if v470_res["ok"] else "error",
        "elapsed_s": v470_res["elapsed_s"],
        "returncode": v470_res["returncode"],
        "all_passed": v470_report_data.get("all_passed"),
        "teacher_mode": v470_report_data.get("teacher_mode"),
        "merkle_boot_verified": v470_report_data.get("merkle_boot_verified"),
        "merkle_head_sha256": v470_report_data.get("merkle_head_sha256"),
        "loop_governor_passed": (v470_report_data.get("loop_governor_stress") or {}).get("passed"),
        "hostile_tcb_audit": (v470_report_data.get("inkling_distillation") or {}).get("hostile_tcb_audit"),
        "stdout_tail": v470_res["stdout"][-1200:],
        "stderr_tail": v470_res["stderr"][-600:],
    }
    print(
        f"  v470_offline status={v470_out['status']} all_passed={v470_out['all_passed']} "
        f"mode={v470_out['teacher_mode']} elapsed={v470_out['elapsed_s']}s",
        flush=True,
    )

    # 3c. Full pytest suite across asi-organism (ignoring v360/test_v360.py)
    pytest_check = run_cmd([sys.executable, "-m", "pytest", "--version"], timeout=15)
    if not pytest_check["ok"]:
        run_cmd([sys.executable, "-m", "pip", "install", "-q", "pytest"], timeout=90)

    pt_res = run_cmd(
        [sys.executable, "-m", "pytest", "--ignore=v360/test_v360.py", "-q"],
        cwd=str(asi_dir),
        timeout=600,
    )
    counts = _parse_pytest_counts(pt_res["stdout"] + "\n" + pt_res["stderr"])
    pytest_out: Dict[str, Any] = {
        "status": "ok" if pt_res["ok"] else "error",
        "elapsed_s": pt_res["elapsed_s"],
        "returncode": pt_res["returncode"],
        "passed": counts["passed"],
        "failed": counts["failed"],
        "skipped": counts["skipped"],
        "errors": counts["errors"],
        "stdout_tail": pt_res["stdout"][-1500:],
        "stderr_tail": pt_res["stderr"][-600:],
    }
    print(
        f"  pytest status={pytest_out['status']} passed={counts['passed']} "
        f"failed={counts['failed']} skipped={counts['skipped']} elapsed={pt_res['elapsed_s']}s",
        flush=True,
    )

    overall_ok = v460_res["ok"] and v470_res["ok"] and pt_res["ok"]
    return {
        "status": "ok" if overall_ok else "error",
        "v460": v460_out,
        "v470_offline": v470_out,
        "pytest": pytest_out,
    }


def step4_signed_report(
    work_dir: Path,
    t_start: float,
    dry_run: bool,
    preflight: Dict[str, Any],
    build_res: Dict[str, Any],
    suite_res: Dict[str, Any],
) -> Path:
    report: Dict[str, Any] = {
        "mode": "thaco_only_no_teacher",
        "kernel_id": "sanathspatil/thaco-only-organism",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dry_run": dry_run,
        "total_elapsed_s": round(time.monotonic() - t_start, 2),
        "preflight": preflight,
        "clone_and_build": build_res,
        "thaco_only_suite": suite_res,
    }
    canonical = json.dumps(report, sort_keys=True, separators=(",", ":")).encode("utf-8")
    report["report_sha256"] = hashlib.sha256(canonical).hexdigest()

    report_path = work_dir / "thaco_only_kaggle_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    v460 = suite_res.get("v460", {})
    v470 = suite_res.get("v470_offline", {})
    pt = suite_res.get("pytest", {})
    print(
        f"[Step 4] Summary:\n"
        f"  report_path={report_path}\n"
        f"  report_sha256={report['report_sha256']}\n"
        f"  dry_run={dry_run} | total_elapsed={report['total_elapsed_s']}s\n"
        f"  v460: status={v460.get('status')} score={v460.get('master_unified_score')} merkle={v460.get('merkle_head')}\n"
        f"  v470: status={v470.get('status')} all_passed={v470.get('all_passed')}\n"
        f"  pytest: status={pt.get('status')} passed={pt.get('passed')} failed={pt.get('failed')} skipped={pt.get('skipped')}",
        flush=True,
    )
    return report_path


def main() -> int:
    parser = argparse.ArgumentParser(description="THACO-Only (No Teacher) Kaggle Verification Runner")
    parser.add_argument("--dry-run", action="store_true", help="Run local validation without cloning or network calls")
    args = parser.parse_args()

    t_start = time.monotonic()
    if Path("/kaggle/working").exists() and not args.dry_run:
        work_dir = Path("/kaggle/working")
    else:
        work_dir = Path("/tmp/thaco_kaggle_dry")
    work_dir.mkdir(parents=True, exist_ok=True)

    preflight = step1_preflight()
    build_res = step2_clone_and_build(work_dir, dry_run=args.dry_run)
    suite_res = step3_thaco_only_suite(work_dir, dry_run=args.dry_run)
    step4_signed_report(
        work_dir=work_dir,
        t_start=t_start,
        dry_run=args.dry_run,
        preflight=preflight,
        build_res=build_res,
        suite_res=suite_res,
    )

    if not args.dry_run and suite_res.get("status") != "ok":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
