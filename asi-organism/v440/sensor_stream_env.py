"""Streaming Noisy Multimodal + OS Telemetry Environment (THACO v44.0).

Generates real streaming sequences of:
  1. Noisy 16x16 vision frames
  2. 128-sample multi-frequency audio buffers
  3. Structured JSON OS/process telemetry (live `os.getloadavg` + `resource.getrusage`)

Adapts all 3 modalities into `v400`'s shared `d_model = 64` FP32 latent space
and verifies online anomaly detection (F1 / precision / recall) + real-time
streaming throughput (`frames_per_sec`).
"""

from __future__ import annotations

import json
import os
import resource
import time
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from v400.multimodal_encoder import (
    D_MODEL,
    _MOD_ROT_AUDIO,
    _MOD_ROT_SYMBOLIC,
    _MOD_ROT_VISION,
    _layer_norm,
    _orthogonal_proj,
)

# Deterministic projections from streaming sensor feature spaces into v400's d_model=64 latent space
_STREAM_PROJ_VISION = _orthogonal_proj(64, D_MODEL, seed=4401)
_STREAM_PROJ_AUDIO = _orthogonal_proj(64, D_MODEL, seed=4402)
_STREAM_PROJ_TELEM = _orthogonal_proj(16, D_MODEL, seed=4403)


@dataclass(frozen=True)
class SensorFrame:
    frame_idx: int
    vision_16x16: np.ndarray  # (16, 16) float32
    audio_128: np.ndarray  # (128,) float32
    telemetry_json: str
    is_anomaly: bool


class SensorStreamEnv:
    """Real-time noisy multimodal + OS telemetry stream adapted to v400 d_model=64."""

    def __init__(self, seed: int = 440) -> None:
        self.rng = np.random.default_rng(seed)
        self._t_grid = np.linspace(0.0, 1.0, 128, dtype=np.float32)

    def _sample_os_telemetry_json(self, frame_idx: int, is_anomaly: bool) -> str:
        try:
            load1, load5, load15 = os.getloadavg()
        except OSError:
            load1, load5, load15 = 0.25, 0.20, 0.15
        ru = resource.getrusage(resource.RUSAGE_SELF)
        cpu_user = float(ru.ru_utime)
        cpu_sys = float(ru.ru_stime)
        max_rss_mb = float(ru.ru_maxrss) / 1024.0
        latency_ms = float(self.rng.normal(4.2, 0.35))
        err_rate = float(max(0.0, self.rng.normal(0.002, 0.0008)))
        queue_depth = int(max(0, round(self.rng.normal(6.0, 1.2))))

        if is_anomaly:
            latency_ms += float(self.rng.uniform(25.0, 45.0))
            err_rate += float(self.rng.uniform(0.18, 0.35))
            queue_depth += int(self.rng.integers(40, 80))

        payload = {
            "frame": frame_idx,
            "load1": round(load1, 4),
            "load5": round(load5, 4),
            "load15": round(load15, 4),
            "cpu_user_s": round(cpu_user, 5),
            "cpu_sys_s": round(cpu_sys, 5),
            "max_rss_mb": round(max_rss_mb, 3),
            "latency_ms": round(latency_ms, 3),
            "err_rate": round(err_rate, 5),
            "queue_depth": queue_depth,
        }
        return json.dumps(payload, separators=(",", ":"))

    def generate_frame(self, frame_idx: int, inject_anomaly: bool = False) -> SensorFrame:
        # 1. Noisy 16x16 vision frame (smooth spatial wave + Gaussian noise; anomaly = bright burst + inversion)
        yy, xx = np.mgrid[0:16, 0:16].astype(np.float32)
        phase = 0.15 * frame_idx
        vis = np.sin(0.4 * xx + phase) * np.cos(0.4 * yy - phase)
        vis += self.rng.normal(0.0, 0.18, size=(16, 16)).astype(np.float32)
        if inject_anomaly:
            vis[4:12, 4:12] += 4.5
            vis[::2, ::2] -= 3.5

        # 2. 128-sample multi-frequency audio buffer (base 4Hz + 9Hz harmonics; anomaly = high-freq chirp + spike)
        aud = (
            0.8 * np.sin(2.0 * np.pi * 4.0 * self._t_grid + phase)
            + 0.4 * np.cos(2.0 * np.pi * 9.0 * self._t_grid)
            + self.rng.normal(0.0, 0.15, size=128)
        ).astype(np.float32)
        if inject_anomaly:
            aud += (2.8 * np.sin(2.0 * np.pi * 37.0 * self._t_grid)).astype(np.float32)
            aud[50:70] += 3.0

        # 3. Structured JSON OS/process telemetry
        telem_json = self._sample_os_telemetry_json(frame_idx, inject_anomaly)

        return SensorFrame(
            frame_idx=frame_idx,
            vision_16x16=vis.astype(np.float32),
            audio_128=aud.astype(np.float32),
            telemetry_json=telem_json,
            is_anomaly=inject_anomaly,
        )

    @staticmethod
    def encode_to_v400_latent(frame: SensorFrame) -> Tuple[np.ndarray, float]:
        """Adapt 16x16 vision + 128-sample audio + JSON telemetry into v400 d_model=64 latent vector.

        Returns (latent_64, raw_energy_feature) where latent_64 has shape (64,) float32.
        """
        # Vision: 2x2 average pool (16x16 -> 8x8 = 64 dims)
        v_pool = frame.vision_16x16.reshape(8, 2, 8, 2).mean(axis=(1, 3)).reshape(64)
        v_energy = float(np.sqrt(np.mean(v_pool * v_pool)))
        v_lat = _layer_norm(v_pool) @ _STREAM_PROJ_VISION @ _MOD_ROT_VISION

        # Audio: real FFT magnitude spectrum (first 64 bins)
        a_fft = np.abs(np.fft.rfft(frame.audio_128))[:64].astype(np.float32)
        a_energy = float(np.sqrt(np.mean(a_fft * a_fft)))
        a_lat = _layer_norm(a_fft) @ _STREAM_PROJ_AUDIO @ _MOD_ROT_AUDIO

        # Telemetry: parse structured JSON -> 16-dim vector
        t_obj = json.loads(frame.telemetry_json)
        t_raw = np.array([
            float(t_obj["load1"]),
            float(t_obj["load5"]),
            float(t_obj["load15"]),
            float(t_obj["latency_ms"]) / 10.0,
            float(t_obj["err_rate"]) * 20.0,
            float(t_obj["queue_depth"]) / 10.0,
            float(t_obj["max_rss_mb"]) / 100.0,
            float(t_obj["cpu_user_s"]),
            float(t_obj["cpu_sys_s"]),
            float(t_obj["latency_ms"]) * float(t_obj["err_rate"]),
            float(t_obj["queue_depth"]) * float(t_obj["err_rate"]),
            v_energy,
            a_energy,
            float(np.max(np.abs(frame.vision_16x16))),
            float(np.max(np.abs(frame.audio_128))),
            1.0,
        ], dtype=np.float32)
        t_lat = _layer_norm(t_raw) @ _STREAM_PROJ_TELEM @ _MOD_ROT_SYMBOLIC

        fused = _layer_norm(v_lat + a_lat + t_lat)
        # Preserve scale-sensitive energy norm alongside normalized v400 latent
        raw_signal = float(
            0.35 * v_energy
            + 0.25 * a_energy
            + 0.20 * (float(t_obj["latency_ms"]) / 10.0)
            + 0.20 * (float(t_obj["queue_depth"]) / 10.0)
        )
        return fused.astype(np.float32), raw_signal


def run_sensor_stream_benchmark(
    num_frames: int = 240,
    warmup_frames: int = 40,
    seed: int = 440,
) -> Dict[str, object]:
    """Stream noisy multimodal + OS telemetry frames, adapt to d_model=64, detect anomalies."""
    env = SensorStreamEnv(seed=seed)
    anomaly_indices = {60, 85, 110, 135, 160, 185, 205, 225}
    anomaly_indices = {i for i in anomaly_indices if warmup_frames <= i < num_frames}

    t0 = time.perf_counter()
    baseline_latents: List[np.ndarray] = []
    baseline_energies: List[float] = []

    tp = fp = fn = tn = 0
    latent_dim_ok = True
    mean_latent: np.ndarray = np.zeros(D_MODEL, dtype=np.float32)
    energy_mean = 0.0
    energy_std = 1.0

    for idx in range(num_frames):
        is_anom = idx in anomaly_indices
        frame = env.generate_frame(idx, inject_anomaly=is_anom)
        latent, energy = env.encode_to_v400_latent(frame)
        if latent.shape != (D_MODEL,) or latent.dtype != np.float32:
            latent_dim_ok = False

        if idx < warmup_frames:
            baseline_latents.append(latent)
            baseline_energies.append(energy)
            if idx == warmup_frames - 1:
                mean_latent = np.mean(np.stack(baseline_latents, axis=0), axis=0)
                energy_mean = float(np.mean(baseline_energies))
                energy_std = float(np.std(baseline_energies)) + 1e-4
            continue

        # Online drift + energy z-score in v400 d_model=64 space
        cos_dist = 1.0 - float(
            np.dot(latent, mean_latent)
            / ((np.linalg.norm(latent) * np.linalg.norm(mean_latent)) + 1e-6)
        )
        z_energy = abs(energy - energy_mean) / energy_std
        score = 0.5 * z_energy + 3.0 * cos_dist
        predicted_anom = score > 3.5

        if predicted_anom and is_anom:
            tp += 1
        elif predicted_anom and not is_anom:
            fp += 1
        elif not predicted_anom and is_anom:
            fn += 1
        else:
            tn += 1

    elapsed = max(time.perf_counter() - t0, 1e-6)
    fps = round(num_frames / elapsed, 2)
    precision = round(tp / max(tp + fp, 1), 4)
    recall = round(tp / max(tp + fn, 1), 4)
    f1 = round((2.0 * precision * recall) / max(precision + recall, 1e-9), 4)

    return {
        "num_frames": num_frames,
        "warmup_frames": warmup_frames,
        "latent_dim": D_MODEL,
        "latent_dim_ok": latent_dim_ok,
        "injected_anomalies": len(anomaly_indices),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "anomaly_f1": f1,
        "frames_per_sec": fps,
        "elapsed_sec": round(elapsed, 4),
        "passed": bool(latent_dim_ok and f1 >= 0.90 and fps >= 100.0),
    }
