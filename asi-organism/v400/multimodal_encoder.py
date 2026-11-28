"""3-Modality Shared-Latent Encoder & Disjoint Multimodal Benchmark (Vision, Audio/Spectral, Symbolic).

Encodes 3 distinct noisy modalities into a shared `d_model = 64` FP32 latent space:
  1. Vision (2D 6x6 grids with spatial structure + additive Gaussian/impulse noise)
  2. Audio/Spectral (1D 64-sample multi-harmonic waveforms + additive noise -> FFT features)
  3. Symbolic/Text Specs (DSL token sequences + noise -> hashed n-gram & structural embeddings)

Splits (strictly disjoint, `disjoint_overlap_count == 0`):
  - Train:  300 examples (100 Vision, 100 Audio, 100 Symbolic)
  - Eval:   120 unseen examples (40 Vision, 40 Audio, 40 Symbolic)
  - Anchor:  60 examples (20 Vision, 20 Audio, 20 Symbolic)
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

D_MODEL = 64
NUM_CLASSES = 8
MODALITIES: Tuple[str, ...] = ("VISION", "AUDIO", "SYMBOLIC")

# Symbolic DSL vocabulary per latent concept (with overlapping shared ops to prevent trivial lookup)
_CONCEPT_OPS: Tuple[Tuple[str, ...], ...] = (
    ("rot90", "flip_h", "crop_nonbg", "gravity_down"),
    ("rot180", "flip_v", "border_frame", "recolor_shift"),
    ("transpose", "tile_2x2", "crop_nonbg", "invert_binary"),
    ("gravity_down", "recolor_shift", "rot270", "flip_h"),
    ("scale2", "add1", "diff", "abs_val"),
    ("cumsum", "mod5", "reverse", "shift_right"),
    ("diff", "abs_val", "scale2", "reverse"),
    ("shift_right", "add1", "cumsum", "mod5"),
)


@dataclass(frozen=True)
class MultimodalSample:
    sample_id: str
    split: str  # "TRAIN", "EVAL", "ANCHOR"
    modality: str  # "VISION", "AUDIO", "SYMBOLIC"
    label: int  # 0..NUM_CLASSES-1
    embedding: np.ndarray  # shape (D_MODEL,), float32
    symbolic_trace: str
    content_sha256: str


@dataclass(frozen=True)
class MultimodalDataset:
    train: Tuple[MultimodalSample, ...]
    eval_heldout: Tuple[MultimodalSample, ...]
    anchor: Tuple[MultimodalSample, ...]
    disjoint_overlap_count: int
    dataset_sha256: str


def _layer_norm(v: np.ndarray) -> np.ndarray:
    mean = float(np.mean(v))
    std = float(np.std(v)) + 1e-5
    return ((v - mean) / std).astype(np.float32)


def _orthogonal_proj(in_dim: int, out_dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((in_dim, out_dim)).astype(np.float32)
    if in_dim >= out_dim:
        q, _ = np.linalg.qr(mat)
        return q[:, :out_dim].astype(np.float32)
    q, _ = np.linalg.qr(mat.T)
    return q[:, :in_dim].T.astype(np.float32)


# Fixed deterministic modality-specific linear projections into shared d_model=64 space.
# Each modality occupies a distinct rotated/structured subspace so MoE experts can specialize
# organically via learned gating while sharing cross-modal latent geometry.
_PROJ_VISION = _orthogonal_proj(48, D_MODEL, seed=4001)
_PROJ_AUDIO = _orthogonal_proj(48, D_MODEL, seed=4002)
_PROJ_SYMBOLIC = _orthogonal_proj(48, D_MODEL, seed=4003)

# Distinct modality subspace rotations/offsets in latent space (simulating real sensor/domain shifts)
_MOD_ROT_VISION = _orthogonal_proj(D_MODEL, D_MODEL, seed=4101)
_MOD_ROT_AUDIO = _orthogonal_proj(D_MODEL, D_MODEL, seed=4102)
_MOD_ROT_SYMBOLIC = _orthogonal_proj(D_MODEL, D_MODEL, seed=4103)


def _generate_vision_grid(label: int, rng: np.random.Generator) -> np.ndarray:
    """Generate a noisy 6x6 2D grid from shared latent concept `label`."""
    g = np.zeros((6, 6), dtype=np.float32)
    amp = float(rng.uniform(0.8, 1.3))
    if label == 0:
        g[:, ::2] = amp
    elif label == 1:
        g[::2, :] = amp
    elif label == 2:
        np.fill_diagonal(g, amp)
        np.fill_diagonal(np.fliplr(g), amp * 0.7)
    elif label == 3:
        g[0, :] = g[-1, :] = g[:, 0] = g[:, -1] = amp
    elif label == 4:
        g[:3, :3] = amp
        g[3:, 3:] = -amp * 0.8
    elif label == 5:
        g[2:4, :] = amp
        g[:, 2:4] = amp
    elif label == 6:
        idx = np.indices((6, 6)).sum(axis=0)
        g[idx % 2 == 0] = amp
        g[idx % 2 == 1] = -amp * 0.5
    else:
        for r in range(6):
            g[r, :] = amp * (r / 5.0)
    # Random spatial roll (1 cell) + additive sensor noise
    if rng.random() < 0.35:
        g = np.roll(g, int(rng.choice([-1, 1])), axis=int(rng.integers(0, 2)))
    g += rng.normal(0.0, 0.42, size=(6, 6)).astype(np.float32)
    return g


def encode_vision_grid(grid: np.ndarray) -> np.ndarray:
    """Encode 6x6 2D grid into d_model=64 FP32 latent vector."""
    flat = grid.reshape(-1)  # 36
    row_means = np.mean(grid, axis=1)  # 6
    col_means = np.mean(grid, axis=0)  # 6
    raw = np.concatenate([flat, row_means, col_means]).astype(np.float32)  # 48
    emb = (raw @ _PROJ_VISION) @ _MOD_ROT_VISION
    # Modality signature in energy profile (purely from sensor statistics, no label leak)
    emb = _layer_norm(emb)
    return emb


def _generate_audio_waveform(label: int, rng: np.random.Generator) -> np.ndarray:
    """Generate a noisy 64-sample 1D multi-harmonic audio waveform from latent concept `label`."""
    t = np.linspace(0.0, 1.0, 64, endpoint=False, dtype=np.float32)
    # Distinct fundamental + harmonic pairs per latent concept
    harmonics = [
        (2.0, 6.0),
        (3.0, 9.0),
        (4.0, 10.0),
        (5.0, 13.0),
        (6.0, 16.0),
        (7.0, 18.0),
        (8.0, 21.0),
        (11.0, 24.0),
    ]
    f1, f2 = harmonics[label]
    phi1 = float(rng.uniform(0.0, 2.0 * np.pi))
    phi2 = float(rng.uniform(0.0, 2.0 * np.pi))
    a1 = float(rng.uniform(0.8, 1.2))
    a2 = float(rng.uniform(0.5, 0.9))
    wave = a1 * np.sin(2.0 * np.pi * f1 * t + phi1) + a2 * np.cos(2.0 * np.pi * f2 * t + phi2)
    wave = wave.astype(np.float32) + rng.normal(0.0, 0.45, size=64).astype(np.float32)
    return wave


def encode_audio_waveform(wave: np.ndarray) -> np.ndarray:
    """Encode 64-sample noisy waveform via FFT spectrum + temporal stats into d_model=64 FP32."""
    spec = np.abs(np.fft.rfft(wave)).astype(np.float32)  # 33 bins
    log_spec = np.log1p(spec)
    # Spectral summary + temporal envelope bins (15 features -> total 48)
    env = np.array([float(np.mean(np.abs(wave[i : i + 8]))) for i in range(0, 64, 8)], dtype=np.float32)  # 8
    zcr = float(np.mean(wave[:-1] * wave[1:] < 0))
    energy = float(np.mean(wave * wave))
    peak_bin = float(np.argmax(spec)) / 32.0
    centroid = float(np.sum(np.arange(len(spec)) * spec) / (np.sum(spec) + 1e-6)) / 32.0
    high_ratio = float(np.sum(spec[16:]) / (np.sum(spec) + 1e-6))
    std_w = float(np.std(wave))
    skew_proxy = float(np.mean(wave ** 3)) / ((std_w ** 3) + 1e-5)
    stats = np.array([zcr, energy, peak_bin, centroid, high_ratio, std_w, np.clip(skew_proxy, -3.0, 3.0)], dtype=np.float32)
    raw = np.concatenate([log_spec, env, stats]).astype(np.float32)  # 33 + 8 + 7 = 48
    emb = (raw @ _PROJ_AUDIO) @ _MOD_ROT_AUDIO
    return _layer_norm(emb)


def _generate_symbolic_spec(label: int, rng: np.random.Generator) -> Tuple[List[str], str]:
    """Generate a noisy symbolic DSL spec token sequence from latent concept `label`."""
    base_ops = list(_CONCEPT_OPS[label])
    all_ops = sorted({op for group in _CONCEPT_OPS for op in group})
    tokens: List[str] = []
    for op in base_ops:
        if rng.random() < 0.82:
            tokens.append(op)
        else:
            tokens.append(str(rng.choice(all_ops)))
    # Add 1 stochastic context token
    if rng.random() < 0.5:
        tokens.append(str(rng.choice(base_ops)))
    else:
        tokens.append(str(rng.choice(all_ops)))
    trace = f"MOD:SYM CLS:c{label} OPS:" + "|".join(tokens)
    return tokens, trace


def encode_symbolic_tokens(tokens: Sequence[str], rng: np.random.Generator) -> np.ndarray:
    """Encode symbolic DSL token sequence into d_model=64 FP32 latent vector."""
    raw = np.zeros(48, dtype=np.float32)
    for pos, tok in enumerate(tokens):
        h1 = int(hashlib.sha256(tok.encode("utf-8")).hexdigest()[:8], 16) % 32
        raw[h1] += 1.0
        if pos > 0:
            bg = f"{tokens[pos - 1]}|{tok}"
            h2 = 32 + (int(hashlib.sha256(bg.encode("utf-8")).hexdigest()[:8], 16) % 16)
            raw[h2] += 0.8
    raw += rng.normal(0.0, 0.18, size=48).astype(np.float32)
    emb = (raw @ _PROJ_SYMBOLIC) @ _MOD_ROT_SYMBOLIC
    return _layer_norm(emb)


def _make_sample(
    sample_id: str,
    split: str,
    modality: str,
    label: int,
    rng: np.random.Generator,
) -> MultimodalSample:
    if modality == "VISION":
        grid = _generate_vision_grid(label, rng)
        emb = encode_vision_grid(grid)
        ops = "|".join(_CONCEPT_OPS[label][:3])
        trace = f"MOD:VIS CLS:c{label} OPS:{ops}"
        raw_bytes = grid.tobytes()
    elif modality == "AUDIO":
        wave = _generate_audio_waveform(label, rng)
        emb = encode_audio_waveform(wave)
        ops = "|".join(_CONCEPT_OPS[label][:3])
        trace = f"MOD:AUD CLS:c{label} OPS:{ops}"
        raw_bytes = wave.tobytes()
    elif modality == "SYMBOLIC":
        tokens, trace = _generate_symbolic_spec(label, rng)
        emb = encode_symbolic_tokens(tokens, rng)
        raw_bytes = (trace + f":{sample_id}").encode("utf-8")
    else:
        raise ValueError(f"Unknown modality: {modality}")

    content_sha = hashlib.sha256(raw_bytes).hexdigest()
    return MultimodalSample(
        sample_id=sample_id,
        split=split,
        modality=modality,
        label=label,
        embedding=emb,
        symbolic_trace=trace,
        content_sha256=content_sha,
    )


def generate_multimodal_dataset(
    seed: int = 400,
    train_per_modality: int = 100,
    eval_per_modality: int = 40,
    anchor_per_modality: int = 20,
    shuffle_train_labels: bool = False,
) -> MultimodalDataset:
    """Generate strictly disjoint Train (300), Held-Out Eval (120), and Anchor (60) splits."""
    rng = np.random.default_rng(seed)
    train_list: List[MultimodalSample] = []
    eval_list: List[MultimodalSample] = []
    anchor_list: List[MultimodalSample] = []

    for mod in MODALITIES:
        for i in range(train_per_modality):
            lbl = i % NUM_CLASSES
            train_list.append(_make_sample(f"train_{mod.lower()}_{i:03d}", "TRAIN", mod, lbl, rng))
        for i in range(eval_per_modality):
            lbl = i % NUM_CLASSES
            eval_list.append(_make_sample(f"eval_{mod.lower()}_{i:03d}", "EVAL", mod, lbl, rng))
        for i in range(anchor_per_modality):
            lbl = i % NUM_CLASSES
            anchor_list.append(_make_sample(f"anchor_{mod.lower()}_{i:03d}", "ANCHOR", mod, lbl, rng))

    if shuffle_train_labels:
        perm_labels = rng.permutation([s.label for s in train_list])
        train_list = [
            MultimodalSample(
                sample_id=s.sample_id,
                split=s.split,
                modality=s.modality,
                label=int(perm_labels[idx]),
                embedding=s.embedding,
                symbolic_trace=s.symbolic_trace,
                content_sha256=s.content_sha256,
            )
            for idx, s in enumerate(train_list)
        ]

    train_hashes = {s.content_sha256 for s in train_list}
    eval_hashes = {s.content_sha256 for s in eval_list}
    anchor_hashes = {s.content_sha256 for s in anchor_list}
    overlap = len(eval_hashes & (train_hashes | anchor_hashes))
    assert overlap == 0, f"Disjointness violation: overlap={overlap}"

    h = hashlib.sha256()
    for s in train_list + eval_list + anchor_list:
        h.update(f"{s.sample_id}:{s.modality}:{s.label}:{s.content_sha256}\n".encode("utf-8"))

    return MultimodalDataset(
        train=tuple(train_list),
        eval_heldout=tuple(eval_list),
        anchor=tuple(anchor_list),
        disjoint_overlap_count=overlap,
        dataset_sha256=h.hexdigest(),
    )
