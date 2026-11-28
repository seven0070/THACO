# THACO v36.0 — Option 2: Expanded ARC-AGI-2 Skills & Frontier Proposer Hook

**Status: PASSED (`total_solved: 5/30 = 16.67%`, `science_ok: true`, Ruflo gate: `eligible_for_human_review`).**

## Verified Improvements
1. **Nearest-Pair `diagonal_ray_and_connect` ([arc_v36_skills.py](file:///home/antigravity/seven0070/THACO/asi-organism/v360/arc_v36_skills.py))**:
   - Fixed to connect only unobstructed nearest diagonal pairs of the primary connector color and emit perpendicular rays at intersected foreign markers.
   - Passed size/density-scaled `25×21` synthetic stress test (`0` spurious reflector-to-reflector connections).
   - Solved **`db695cfb`** on **all 5 train pairs AND the held-out `25×21` test input**, raising verified ARC-AGI-2 solves from `4/30` → **`5/30` (`16.67%`)**: `16de56c4`, `1ae2feb7`, `28a6681f`, `58490d8a`, `db695cfb` ([v360_option2.json](file:///home/antigravity/seven0070/THACO/asi-organism/v360/results/v360_option2.json)).
   - Ruflo `v3.80.10` gate: **`eligible_for_human_review`** (`boot_ok: true`, `thaco:v360:option2`).

2. **Pluggable `--frontier-endpoint` & `--frontier-cache` ([thaco_rsi_evolver.py](file:///home/antigravity/seven0070/thaco-rsi-engine/thaco_rsi_evolver.py))**:
   - Wired outside `TCB_START..TCB_END` (preserving `tcb_sha256: edf2d2a647dc32f48c21a72d3256439b3b8ea640d215266600e4dda53ddac94e`) so untrusted OpenAI-compatible code proposers can synthesize general `def transform(grid):` programs evaluated by `TCBKernel`.
   - Verified end-to-end against a local mock endpoint with SHA-256 caching.
