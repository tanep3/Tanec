# Task: Tanec Experiment 1, Unit 1 — core codec (Python)

Work in this repository (tanep3/Tanec). Read `docs/spec-v0.2.md` sections 3, 4, and 7 first; they are the normative source for this task.

Create a Python package under `experiments/exp1/` implementing the Tanec logical core (no optics, no images yet):

1. `tanec_core.py`:
   - Combinadic rank/unrank for the 8x8 constant-weight block code, exactly per spec section 3: cell numbering row-major from top-left 0..63, black=1, colex rank r = sum C(b[i], i+1) over the 32 black cells in ascending order; valid ranks 0 .. 2^60-1; out-of-range ranks must be detectable.
   - Byte stream <-> sequence of 60-bit block values: MSB-first bit packing (document this as the experiment convention in the code), with the final partial block padded with zero bits; expose the padding length handling explicitly.
   - Product check (spec section 4): build the (rows x cols) block matrix with row checks, column checks, and the corner block so every row and column XORs to 0. Data area default: 23 block columns (per spec v0.2 section 2), parameterised.
   - Decoder: peeling for erasures; single-error correction via row/column syndrome intersection; mixed error+erasure recovery that tries BOTH candidates (erasure restored from its row, and from its column), applies single-error correction to each, and accepts only a candidate passing full syndrome check + CRC; identical candidates deduplicated; multiple distinct passing candidates = failure (ambiguous). Explicit failure results (erasures remain / syndrome mismatch / CRC mismatch) — never silently return wrong data.
   - CRC-32C (Castagnoli) implemented in pure Python (table-based): poly 0x1EDC6F41, refin/refout true, init 0xFFFFFFFF, xorout 0xFFFFFFFF. Must reproduce the check value: CRC32C(b"123456789") == 0xE3069283.
   - Scramble: a simple deterministic reversible XOR PRBS, switchable on/off, documented in code. Default ON for payload paths, but tests must also run with it OFF.
   - High-level API: `encode_payload(data: bytes, block_cols: int = 23) -> list[int]` (grid of block values including checks, after interleave=None for this unit) and `decode_payload(blocks, block_cols, erasures: set[int]) -> bytes` raising/returning explicit failure.
2. `golden_vectors.py` + generated `golden_vectors.json`: export test vectors (rank 0, 1, 2^60-1, a mid value, all-zero input, a real-ish payload, odd block counts) as JSON so a future Rust implementation can verify against them.
3. `tests/` (pytest): rank/unrank round-trip on random weights-32 sets and brute-force cross-check on a small analogue (e.g. 4x4 weight-8 with the same colex rule); byte packing round-trips incl. odd lengths; CRC check value; product-check round-trips; correction of 1 error at many positions; recovery of 1, 2, 3 erasures at many positions; 1 error + 1 erasure mixed cases (including same-row case from the spec review); the 3-error mis-correction example must be caught by CRC; 4-erasure rectangle must fail explicitly (not return wrong data); 6-erasure cycle must fail explicitly.

Constraints: Python 3 standard library only. Keep files focused and readable. Do not modify docs/ or README. Commit your work on a new branch named `exp1-core` with clear commit messages. When finished, print a summary of what you built and the test results.
