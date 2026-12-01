"""Compare the C++ engine's output against the Hugging Face reference.

C++ side writes raw little-endian float32 to <cpp_dir>/<name>.bin (same names as ref/*.npy)
and the greedy token ids to <cpp_dir>/generated_ids.txt.

A tensor is OK if max_abs_error / max(|reference|) < rtol. (A fixed absolute tolerance is
misleading here: some hidden-state values are in the hundreds.)

Usage: python python/compare.py --ref ref --cpp cpp_dump
"""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="ref")
    ap.add_argument("--cpp", default="cpp_dump")
    ap.add_argument("--rtol", type=float, default=1e-3)
    args = ap.parse_args()

    print(f"{'tensor':16s} {'max_abs':>10s} {'rel_err':>10s}  status")
    for npy in sorted(Path(args.ref).glob("*.npy")):
        binf = Path(args.cpp) / f"{npy.stem}.bin"
        if not binf.exists():
            print(f"{npy.stem:16s} {'-':>10s} {'-':>10s}  (no C++ dump)")
            continue
        ref = np.load(npy)
        mine = np.fromfile(binf, dtype="<f4")
        if mine.size != ref.size:
            print(f"{npy.stem:16s} size mismatch: ref {ref.size}, cpp {mine.size}")
            continue
        max_abs = np.abs(mine.reshape(ref.shape) - ref).max()
        rel = max_abs / (np.abs(ref).max() + 1e-12)
        print(f"{npy.stem:16s} {max_abs:10.2e} {rel:10.2e}  {'OK' if rel < args.rtol else 'MISMATCH'}")

    gen_c, gen_r = Path(args.cpp) / "generated_ids.txt", Path(args.ref) / "generation.json"
    if gen_c.exists() and gen_r.exists():
        mine = [int(t) for t in gen_c.read_text().split()]
        ref = json.loads(gen_r.read_text())
        want = ref["greedy_ids"][: len(mine)]
        bad = next((i for i, (a, b) in enumerate(zip(mine, want)) if a != b), None)
        print()
        if bad is None and len(mine) <= len(ref["greedy_ids"]):
            print(f"GENERATION: all {len(mine)} tokens match Hugging Face")
        else:
            print(f"GENERATION: first mismatch at token {bad}")
        print("  prompt  :", repr(ref["prompt"]))
        print("  HF text :", repr(ref["greedy_text"]))


if __name__ == "__main__":
    main()