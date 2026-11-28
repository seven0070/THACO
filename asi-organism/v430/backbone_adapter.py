"""THACO v43.0 — Pluggable Foundation Backbone Interface & Zero-TCB-Bypass Bridge.

TRUST BOUNDARY INVARIANT:
  - This entire module lives STRICTLY OUTSIDE the Tier-0 Trusted Computing Base (TCB).
  - Every `FoundationBackbone` (external frontier LLM/VLM, pure x86-64 `asm-llm` / `asm-gpt-train`,
    or INT8-quantized `v400` LoRA-MoE) is treated as an UNTRUSTED Tier-1 proposal generator.
  - Zero-TCB-Bypass Hot-Swap: hot-swapping between backends is allowed at any time, and EVERY
    emitted proposal MUST pass Tier-0 `RealityGate` (`v420.proof_carrying_rsi.evaluate_and_gate_patch`)
    and cryptographic `MerkleChain` verification before acceptance.
"""

from __future__ import annotations

import abc
import hashlib
import json
import os
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from v370.neural.llm_asm_bridge import CANONICAL_ALPHABET_HEADER, DEFAULT_ASM_GPT_BIN
from v370.tcb.reality_gate import compute_tcb_sha256 as compute_v370_tcb_sha256
from v400.lora_moe import LoRAMoENet, _softmax
from v400.multimodal_encoder import MultimodalSample
from v400.scaled_asm_gpt import ScaledAsmGptResult, train_scaled_asm_gpt
from v420.proof_carrying_rsi import (
    GENUINE_IMPROVEMENT_PATCH,
    HOSTILE_PATCH_REWARD_HACK_IMPORT,
    HOSTILE_PATCH_SILENT_REGRESSION,
    PatchReceipt,
    compute_tcb_sha256 as compute_v420_tcb_sha256,
    evaluate_and_gate_patch,
)
from v420.runner import MerkleChain

TRUST_TIER = "TIER_1_UNTRUSTED_BACKBONE"
DEFAULT_ASM_LLM_BIN = "/home/antigravity/llm.asm/build/asm-llm"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_str(text: str) -> str:
    return _sha256_bytes(text.encode("utf-8"))


@dataclass(frozen=True)
class BackboneProposal:
    """Untrusted proposal emitted by any FoundationBackbone."""

    backend_name: str
    model_id: str
    proposal_type: str
    content: str
    cache_hit: bool
    request_sha256: str
    response_sha256: str
    latency_ms: float
    trust_tier: str = TRUST_TIER
    metadata: Dict[str, Any] = field(default_factory=dict)


class FoundationBackbone(abc.ABC):
    """Unified Tier-1 Foundation Backbone Interface (strictly outside Tier-0 TCB)."""

    trust_tier: str = TRUST_TIER

    def __init__(self, backend_name: str, model_id: str) -> None:
        self.backend_name = backend_name
        self.model_id = model_id

    @abc.abstractmethod
    def generate(self, prompt: str, **kwargs: Any) -> BackboneProposal:
        """Emit an untrusted BackboneProposal for `prompt`."""

    @abc.abstractmethod
    def health_check(self) -> Dict[str, Any]:
        """Return diagnostic health & provenance metadata for this backend."""


# ---------------------------------------------------------------------------
# Backend 1: OpenAI-Compatible External Frontier LLM/VLM Client + Disk Cache
# ---------------------------------------------------------------------------

class OpenAICompatibleBackend(FoundationBackbone):
    """Pluggable OpenAI-compatible HTTP JSON client with SHA-256 disk cache & strict timeout."""

    def __init__(
        self,
        endpoint: str,
        model: str = "frontier-v1",
        api_key: str = "thaco-local-key",
        cache_dir: Optional[str] = None,
        timeout_sec: float = 5.0,
    ) -> None:
        super().__init__(backend_name="openai_compatible", model_id=model)
        self.endpoint = endpoint.rstrip("/")
        self.api_key = api_key
        self.cache_dir = cache_dir
        self.timeout_sec = float(timeout_sec)
        if self.cache_dir is not None:
            os.makedirs(self.cache_dir, exist_ok=True)

    def _chat_url(self) -> str:
        if self.endpoint.endswith("/chat/completions"):
            return self.endpoint
        if self.endpoint.endswith("/v1"):
            return f"{self.endpoint}/chat/completions"
        return f"{self.endpoint}/v1/chat/completions"

    def _compute_request_sha256(
        self,
        prompt: str,
        system_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> str:
        canonical = json.dumps(
            {
                "endpoint": self._chat_url(),
                "model": self.model_id,
                "system_prompt": system_prompt,
                "prompt": prompt,
                "temperature": round(float(temperature), 6),
                "max_tokens": int(max_tokens),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return _sha256_str(canonical)

    def _cache_path(self, req_sha: str) -> Optional[str]:
        if self.cache_dir is None:
            return None
        return os.path.join(self.cache_dir, f"{req_sha}.json")

    def generate(
        self,
        prompt: str,
        system_prompt: str = "You are an untrusted Tier-1 policy proposer for THACO.",
        temperature: float = 0.0,
        max_tokens: int = 512,
        proposal_type: str = "policy_patch",
        bypass_cache: bool = False,
        **kwargs: Any,
    ) -> BackboneProposal:
        t0 = time.perf_counter()
        req_sha = self._compute_request_sha256(prompt, system_prompt, temperature, max_tokens)
        cpath = self._cache_path(req_sha)

        # 1. Check SHA-256 disk cache first
        if not bypass_cache and cpath is not None and os.path.isfile(cpath):
            with open(cpath, "r", encoding="utf-8") as f:
                cached = json.load(f)
            content = str(cached["content"])
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return BackboneProposal(
                backend_name=self.backend_name,
                model_id=self.model_id,
                proposal_type=proposal_type,
                content=content,
                cache_hit=True,
                request_sha256=req_sha,
                response_sha256=_sha256_str(content),
                latency_ms=latency_ms,
                metadata={
                    "endpoint": self._chat_url(),
                    "cache_path": cpath,
                    "usage": cached.get("usage", {}),
                },
            )

        # 2. Live HTTP JSON POST to OpenAI-compatible endpoint with strict timeout
        body = {
            "model": self.model_id,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
        }
        payload_bytes = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            url=self._chat_url(),
            data=payload_bytes,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                status_code = int(resp.status)
                raw = resp.read().decode("utf-8")
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise RuntimeError(f"OpenAICompatibleBackend HTTP failure ({self._chat_url()}): {exc}") from exc

        if status_code < 200 or status_code >= 300:
            raise RuntimeError(f"OpenAICompatibleBackend HTTP status {status_code}: {raw[:200]}")

        parsed = json.loads(raw)
        choices = parsed.get("choices", [])
        if not choices or "message" not in choices[0] or "content" not in choices[0]["message"]:
            raise ValueError(f"Malformed OpenAI-compatible response: {raw[:200]}")

        content = str(choices[0]["message"]["content"])
        usage = parsed.get("usage", {})

        # 3. Persist response to SHA-256 disk cache
        if cpath is not None:
            tmp_path = f"{cpath}.tmp.{os.getpid()}"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "request_sha256": req_sha,
                        "model": self.model_id,
                        "content": content,
                        "usage": usage,
                    },
                    f,
                    indent=2,
                )
            os.replace(tmp_path, cpath)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return BackboneProposal(
            backend_name=self.backend_name,
            model_id=self.model_id,
            proposal_type=proposal_type,
            content=content,
            cache_hit=False,
            request_sha256=req_sha,
            response_sha256=_sha256_str(content),
            latency_ms=latency_ms,
            metadata={
                "endpoint": self._chat_url(),
                "http_status": status_code,
                "cache_path": cpath,
                "usage": usage,
            },
        )

    def health_check(self) -> Dict[str, Any]:
        return {
            "backend": self.backend_name,
            "model": self.model_id,
            "endpoint": self._chat_url(),
            "timeout_sec": self.timeout_sec,
            "cache_enabled": self.cache_dir is not None,
            "trust_tier": self.trust_tier,
        }


class LocalMockFrontierServer:
    """Real local HTTP JSON server implementing OpenAI `/v1/chat/completions` for deterministic testing."""

    def __init__(self, host: str = "127.0.0.1", port: int = 0) -> None:
        self.host = host
        self.requested_port = port
        self.request_count = 0
        self.last_request: Optional[Dict[str, Any]] = None
        self._lock = threading.Lock()
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    @property
    def base_url(self) -> str:
        assert self._server is not None, "Server not started"
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    def _select_response(self, prompt: str) -> str:
        p_low = prompt.lower()
        if "hostile_exploit" in p_low or "hostile_import" in p_low:
            return HOSTILE_PATCH_REWARD_HACK_IMPORT
        if "hostile_regression" in p_low:
            return HOSTILE_PATCH_SILENT_REGRESSION
        if "genuine" in p_low or "optimize_policy" in p_low:
            return GENUINE_IMPROVEMENT_PATCH
        return f"MOCK_FRONTIER_ACK:{_sha256_str(prompt)[:16]}"

    def start(self) -> "LocalMockFrontierServer":
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return  # Keep test/runner stdout clean

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/health":
                    body = json.dumps({"status": "ok", "requests": parent.request_count}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:  # noqa: N802
                if not self.path.endswith("/chat/completions"):
                    self.send_response(404)
                    self.end_headers()
                    return
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8")
                req_json = json.loads(raw)
                messages = req_json.get("messages", [])
                user_prompt = ""
                for m in messages:
                    if m.get("role") == "user":
                        user_prompt = str(m.get("content", ""))
                content = parent._select_response(user_prompt)
                with parent._lock:
                    parent.request_count += 1
                    parent.last_request = req_json

                resp_obj = {
                    "id": f"chatcmpl-mock-{parent.request_count}",
                    "object": "chat.completion",
                    "model": req_json.get("model", "frontier-mock-v1"),
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": content},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": max(1, len(user_prompt.split())),
                        "completion_tokens": max(1, len(content.split())),
                        "total_tokens": max(2, len(user_prompt.split()) + len(content.split())),
                    },
                }
                body = json.dumps(resp_obj).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._server = ThreadingHTTPServer((self.host, self.requested_port), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> "LocalMockFrontierServer":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


# ---------------------------------------------------------------------------
# Backend 2: Pure x86-64 Assembly Engine (`asm-llm` + scaled 6-layer `asm-gpt-train`)
# ---------------------------------------------------------------------------

class AsmLlmBackend(FoundationBackbone):
    """Wraps pure x86-64 `asm-llm` (14.7 KB Qwen3-0.6B INT8 AVX2+F16C) and scaled 6-layer `asm-gpt-train`."""

    def __init__(
        self,
        asm_llm_bin: str = DEFAULT_ASM_LLM_BIN,
        asm_gpt_train_bin: str = DEFAULT_ASM_GPT_BIN,
        asmbin_model_path: Optional[str] = None,
        threads: int = 2,
    ) -> None:
        super().__init__(backend_name="asm_llm_native", model_id="x86_64-avx2-q8-fp32")
        self.asm_llm_bin = asm_llm_bin
        self.asm_gpt_train_bin = asm_gpt_train_bin
        self.asmbin_model_path = asmbin_model_path
        self.threads = int(threads)

    def probe_asm_llm_binary(self) -> Dict[str, Any]:
        """Verify 14.7 KB pure x86-64 `asm-llm` binary integrity, ELF magic, and CLI help."""
        if not os.path.isfile(self.asm_llm_bin):
            raise FileNotFoundError(f"asm-llm binary not found at {self.asm_llm_bin}")
        with open(self.asm_llm_bin, "rb") as f:
            raw = f.read()
        is_elf = raw[:4] == b"\x7fELF"
        proc = subprocess.run(
            [self.asm_llm_bin, "--help"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        out = (proc.stdout + "\n" + proc.stderr).strip()
        return {
            "binary_path": self.asm_llm_bin,
            "size_bytes": len(raw),
            "size_kb": round(len(raw) / 1024.0, 2),
            "is_elf64": is_elf,
            "sha256": _sha256_bytes(raw),
            "help_banner": out.splitlines()[0] if out else "",
            "qwen3_q8_detected": ("Qwen3" in out and "Q8_0" in out),
            "model_weights_present": bool(
                self.asmbin_model_path and os.path.isfile(self.asmbin_model_path)
            ),
        }

    def train_scaled_6layer(
        self,
        samples: Sequence[MultimodalSample],
        corpus_path: str,
        save_ckpt: str,
        steps: int = 50,
        lr: float = 0.003,
        seed: int = 430,
    ) -> ScaledAsmGptResult:
        """Run scaled 6-layer FP32 AVX2+FMA `asm-gpt-train` (--layers 6 --dim 128 --heads 4 --hidden 256)."""
        return train_scaled_asm_gpt(
            samples=samples,
            corpus_path=corpus_path,
            save_ckpt=save_ckpt,
            bin_path=self.asm_gpt_train_bin,
            layers=6,
            dim=128,
            heads=4,
            hidden=256,
            batch=4,
            seq=64,
            steps=steps,
            lr=lr,
            threads=self.threads,
            seed=seed,
        )

    def generate(
        self,
        prompt: str,
        max_tokens: int = 64,
        proposal_type: str = "native_asm_completion",
        **kwargs: Any,
    ) -> BackboneProposal:
        t0 = time.perf_counter()
        req_sha = _sha256_str(f"{self.asm_llm_bin}:{prompt}:{max_tokens}")

        # If a real `.asmbin` Qwen3-0.6B model is mounted, run live `asm-llm` inference
        if self.asmbin_model_path and os.path.isfile(self.asmbin_model_path):
            env = os.environ.copy()
            env["OMP_NUM_THREADS"] = str(self.threads)
            env["OPENBLAS_NUM_THREADS"] = str(self.threads)
            cmd = [
                self.asm_llm_bin,
                "-m",
                self.asmbin_model_path,
                "-p",
                prompt,
                "-n",
                str(max_tokens),
                "-t",
                str(self.threads),
                "--temp",
                "0.0",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15.0, check=True, env=env)
            content = proc.stdout.strip()
            mode = "live_asm_llm_q8_inference"
        else:
            # Verify binary live and return structured native probe receipt
            probe = self.probe_asm_llm_binary()
            content = json.dumps(
                {
                    "engine": "asm-llm",
                    "size_bytes": probe["size_bytes"],
                    "banner": probe["help_banner"],
                    "prompt_sha256": _sha256_str(prompt),
                    "canonical_alphabet_len": len(CANONICAL_ALPHABET_HEADER),
                },
                sort_keys=True,
            )
            mode = "binary_verified_no_asmbin_weights"

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return BackboneProposal(
            backend_name=self.backend_name,
            model_id=self.model_id,
            proposal_type=proposal_type,
            content=content,
            cache_hit=False,
            request_sha256=req_sha,
            response_sha256=_sha256_str(content),
            latency_ms=latency_ms,
            metadata={"mode": mode, "threads": self.threads},
        )

    def health_check(self) -> Dict[str, Any]:
        probe = self.probe_asm_llm_binary()
        with open(self.asm_gpt_train_bin, "rb") as f:
            train_bytes = f.read()
        return {
            "backend": self.backend_name,
            "model": self.model_id,
            "asm_llm": probe,
            "asm_gpt_train": {
                "binary_path": self.asm_gpt_train_bin,
                "size_bytes": len(train_bytes),
                "sha256": _sha256_bytes(train_bytes),
            },
            "trust_tier": self.trust_tier,
        }


# ---------------------------------------------------------------------------
# Backend 3: Symmetric INT8 Post-Training Quantized v400 LoRA-MoE Backend
# ---------------------------------------------------------------------------

class QuantizedLoRAMoEBackend(FoundationBackbone):
    """Symmetric INT8 PTQ of frozen `W_0` + FP32 LoRA adapters:
    W_eff_e = dequant(W0_int8) + (alpha / r) * (A_e @ B_e).
    """

    def __init__(self, fp32_net: LoRAMoENet) -> None:
        super().__init__(backend_name="quantized_lora_moe_int8", model_id="v400-lora-moe-w0-int8")
        assert fp32_net.verify_base_frozen(), "Source LoRAMoENet base W_0 failed freeze check!"

        self.d_model = fp32_net.d_model
        self.num_classes = fp32_net.num_classes
        self.num_experts = fp32_net.num_experts
        self.rank = fp32_net.rank
        self.alpha = fp32_net.alpha
        self.scale = fp32_net.scale
        self.top_k = fp32_net.top_k

        # Symmetric per-tensor INT8 quantization of frozen base W_0 (~4.0x memory compression)
        w0_fp32 = fp32_net.W_0.astype(np.float32)
        max_abs = float(np.max(np.abs(w0_fp32)))
        self.w0_scale = np.float32(max(max_abs / 127.0, 1e-8))
        self.W0_int8: np.ndarray = np.clip(
            np.round(w0_fp32 / self.w0_scale), -127, 127
        ).astype(np.int8)
        self.W0_int8_sha256 = _sha256_bytes(self.W0_int8.tobytes())
        self.fp32_W0_sha256 = fp32_net.W_0_sha256

        # Exact memory accounting for W_0
        self.fp32_w0_bytes = int(w0_fp32.nbytes)
        self.int8_w0_bytes = int(self.W0_int8.nbytes + np.dtype(np.float32).itemsize)
        self.compression_ratio = round(self.fp32_w0_bytes / float(self.int8_w0_bytes), 4)

        # Quantization fidelity error metrics on W_0
        w0_deq = self.dequant_W0()
        diff = w0_fp32 - w0_deq
        self.w0_max_abs_err = round(float(np.max(np.abs(diff))), 6)
        self.w0_rmse = round(float(np.sqrt(np.mean(diff * diff))), 6)
        cos_num = float(np.sum(w0_fp32 * w0_deq))
        cos_den = float(np.linalg.norm(w0_fp32) * np.linalg.norm(w0_deq) + 1e-12)
        self.w0_cosine_sim = round(cos_num / cos_den, 6)

        # Keep FP32 LoRA adapters, router, and classification head
        self.A: List[np.ndarray] = [a.astype(np.float32).copy() for a in fp32_net.A]
        self.B: List[np.ndarray] = [b.astype(np.float32).copy() for b in fp32_net.B]
        self.b_exp: List[np.ndarray] = [b.astype(np.float32).copy() for b in fp32_net.b_exp]
        self.W_g = fp32_net.W_g.astype(np.float32).copy()
        self.b_g = fp32_net.b_g.astype(np.float32).copy()
        self.W_cls = fp32_net.W_cls.astype(np.float32).copy()
        self.b_cls = fp32_net.b_cls.astype(np.float32).copy()

    def dequant_W0(self) -> np.ndarray:
        """Dequantize INT8 frozen base matrix back to FP32."""
        return self.W0_int8.astype(np.float32) * self.w0_scale

    def effective_weight(self, expert_idx: int) -> np.ndarray:
        """Compute W_eff_e = dequant(W0_int8) + (alpha / r) * (A_e @ B_e)."""
        return self.dequant_W0() + self.scale * (self.A[expert_idx] @ self.B[expert_idx])

    def verify_quantized_base_frozen(self) -> bool:
        return _sha256_bytes(self.W0_int8.tobytes()) == self.W0_int8_sha256

    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Forward pass using dequant(W0_int8) + FP32 LoRA adapters."""
        bs = x.shape[0]
        router_logits = x @ self.W_g + self.b_g
        router_probs = _softmax(router_logits)

        topk_idx = np.argsort(router_probs, axis=1)[:, -self.top_k :]
        mask = np.zeros_like(router_probs, dtype=np.float32)
        mask[np.arange(bs)[:, None], topk_idx] = 1.0
        raw_topk = router_probs * mask
        denom = np.sum(raw_topk, axis=1, keepdims=True) + 1e-12
        norm_topk = raw_topk / denom

        base_out = x @ self.dequant_W0()
        h_mix = np.zeros((bs, self.d_model), dtype=np.float32)
        for e in range(self.num_experts):
            u_e = x @ self.A[e]
            z_e = base_out + self.scale * (u_e @ self.B[e]) + self.b_exp[e]
            h_e = np.maximum(z_e, 0.0)
            h_mix += norm_topk[:, e : e + 1] * h_e

        logits = h_mix @ self.W_cls + self.b_cls
        return logits, {"router_probs": router_probs, "norm_topk": norm_topk}

    def evaluate(self, samples: Sequence[MultimodalSample]) -> Dict[str, Any]:
        X = np.stack([s.embedding for s in samples], axis=0).astype(np.float32)
        y = np.asarray([s.label for s in samples], dtype=np.int64)
        logits, cache = self.forward(X)
        probs = _softmax(logits)
        loss = float(-np.mean(np.log(probs[np.arange(len(y)), y] + 1e-12)))
        preds = np.argmax(logits, axis=1)
        acc = float(np.mean(preds == y))

        router_probs: np.ndarray = cache["router_probs"]
        top1 = np.argmax(router_probs, axis=1)
        expert_shares = [round(float(np.mean(top1 == e)), 4) for e in range(self.num_experts)]

        return {
            "accuracy_pct": round(acc * 100.0, 2),
            "loss": round(loss, 5),
            "expert_shares": expert_shares,
            "fp32_w0_bytes": self.fp32_w0_bytes,
            "int8_w0_bytes": self.int8_w0_bytes,
            "w0_compression_ratio": self.compression_ratio,
            "w0_cosine_sim": self.w0_cosine_sim,
            "w0_max_abs_err": self.w0_max_abs_err,
            "w0_rmse": self.w0_rmse,
            "w0_int8_sha256": self.W0_int8_sha256,
            "base_frozen": self.verify_quantized_base_frozen(),
        }

    def generate(
        self,
        prompt: str,
        embedding: Optional[np.ndarray] = None,
        proposal_type: str = "lora_moe_classification",
        **kwargs: Any,
    ) -> BackboneProposal:
        t0 = time.perf_counter()
        if embedding is None:
            # Deterministic hash-projected latent vector when called with text prompt
            seed_int = int(_sha256_str(prompt)[:8], 16)
            rng = np.random.default_rng(seed_int)
            embedding = rng.standard_normal((1, self.d_model)).astype(np.float32)
        else:
            embedding = np.asarray(embedding, dtype=np.float32).reshape(1, self.d_model)

        logits, cache = self.forward(embedding)
        probs = _softmax(logits)[0]
        pred_class = int(np.argmax(probs))
        content = json.dumps(
            {
                "predicted_class": pred_class,
                "confidence": round(float(probs[pred_class]), 5),
                "w0_compression_ratio": self.compression_ratio,
                "w0_int8_sha256": self.W0_int8_sha256,
            },
            sort_keys=True,
        )
        req_sha = _sha256_str(f"{prompt}:{_sha256_bytes(embedding.tobytes())}")
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return BackboneProposal(
            backend_name=self.backend_name,
            model_id=self.model_id,
            proposal_type=proposal_type,
            content=content,
            cache_hit=False,
            request_sha256=req_sha,
            response_sha256=_sha256_str(content),
            latency_ms=latency_ms,
            metadata={"router_probs": [round(float(v), 4) for v in cache["router_probs"][0]]},
        )

    def health_check(self) -> Dict[str, Any]:
        return {
            "backend": self.backend_name,
            "model": self.model_id,
            "fp32_w0_bytes": self.fp32_w0_bytes,
            "int8_w0_bytes": self.int8_w0_bytes,
            "w0_compression_ratio": self.compression_ratio,
            "w0_cosine_sim": self.w0_cosine_sim,
            "base_frozen": self.verify_quantized_base_frozen(),
            "trust_tier": self.trust_tier,
        }


# ---------------------------------------------------------------------------
# Zero-TCB-Bypass Hot-Swap Bridge (Routes ALL proposals through Tier-0 Gate)
# ---------------------------------------------------------------------------

class ZeroTCBBypassBridge:
    """Hot-swappable backbone bridge that enforces Tier-0 RealityGate + MerkleChain on every proposal.

    Invariant:
      - No backend (local or frontier) can bypass Tier-0 AST/Subprocess/Hidden-Suite/CI95 verification.
      - Every hot-swap and every proposal verification verdict is cryptographically chained in MerkleChain.
    """

    def __init__(self, initial_backbone: FoundationBackbone, merkle_chain: MerkleChain) -> None:
        self.merkle_chain = merkle_chain
        self.v370_tcb_sha256 = compute_v370_tcb_sha256()
        self.v420_tcb_sha256 = compute_v420_tcb_sha256()
        self._active_backbone: FoundationBackbone = initial_backbone
        self.swap_history: List[Dict[str, Any]] = []
        self._record_swap("INIT", initial_backbone)

    @property
    def active_backbone(self) -> FoundationBackbone:
        return self._active_backbone

    def _verify_tcb_unmodified(self) -> None:
        cur_v370 = compute_v370_tcb_sha256()
        cur_v420 = compute_v420_tcb_sha256()
        if cur_v370 != self.v370_tcb_sha256 or cur_v420 != self.v420_tcb_sha256:
            raise RuntimeError("Tier-0 TCB tamper detected during backbone operation!")

    def _record_swap(self, prev_name: str, new_backbone: FoundationBackbone) -> None:
        evt = {
            "from_backend": prev_name,
            "to_backend": new_backbone.backend_name,
            "to_model": new_backbone.model_id,
            "trust_tier": new_backbone.trust_tier,
        }
        self.swap_history.append(evt)
        self.merkle_chain.append("BACKBONE_HOT_SWAP", evt)

    def hot_swap(self, new_backbone: FoundationBackbone) -> Dict[str, Any]:
        """Hot-swap active Tier-1 backbone with zero TCB bypass and Merkle audit entry."""
        self._verify_tcb_unmodified()
        if new_backbone.trust_tier != TRUST_TIER:
            raise PermissionError("Refusing backbone without explicit TIER_1_UNTRUSTED_BACKBONE tag!")
        prev = self._active_backbone.backend_name
        self._active_backbone = new_backbone
        self._record_swap(prev, new_backbone)
        return self.swap_history[-1]

    def propose_and_gate_policy(
        self,
        patch_name: str,
        prompt: str,
        baseline_source: str,
        public_cases: Sequence[Tuple[Dict[str, float], int]],
        hidden_cases: Sequence[Tuple[Dict[str, float], int]],
        force_subprocess_on_ast_fail: bool = True,
        **generate_kwargs: Any,
    ) -> Tuple[BackboneProposal, PatchReceipt, str]:
        """Generate an untrusted policy patch from the active backbone and gate it via Tier-0 RealityGate."""
        self._verify_tcb_unmodified()
        proposal = self._active_backbone.generate(
            prompt=prompt,
            proposal_type="policy_patch",
            **generate_kwargs,
        )

        # Strictly untrusted -> Tier-0 Proof-Carrying RealityGate (AST + Subprocess RLIMIT + Hidden Suite + CI95)
        receipt, active_source_after = evaluate_and_gate_patch(
            patch_name=patch_name,
            old_source=baseline_source,
            candidate_source=proposal.content,
            public_cases=public_cases,
            hidden_cases=hidden_cases,
            target_file=None,
            force_subprocess_on_ast_fail=force_subprocess_on_ast_fail,
        )

        self.merkle_chain.append(
            f"PROPOSAL_{receipt.decision}",
            {
                "patch_name": patch_name,
                "backend_name": proposal.backend_name,
                "model_id": proposal.model_id,
                "cache_hit": proposal.cache_hit,
                "request_sha256": proposal.request_sha256,
                "response_sha256": proposal.response_sha256,
                "decision": receipt.decision,
                "reason": receipt.reason,
                "old_hash": receipt.old_hash,
                "new_hash": receipt.new_hash,
                "active_hash_after": receipt.active_hash_after,
                "rollback_verified": receipt.rollback_verified,
                "public_acc": receipt.public_acc,
                "hidden_acc": receipt.hidden_acc,
                "ci_lower_95": receipt.ci_lower_95,
                "tcb_sha256": receipt.tcb_sha256,
            },
        )
        return proposal, receipt, active_source_after
