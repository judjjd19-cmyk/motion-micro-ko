"""Build standalone motion_bank.npz from a preprocessed motion .npz file.

Required keys in input .npz:
  q: (N, 320, 54) float   # 64 prefix + 256 future 54-DoF poses
  a: (N, 66)      float   # anchor root position (3) + 21-joint ZXY Euler deg (63)
  o: (N, 21, 3)   float   # 21-joint bone offsets
  B: (54, 66)     float   # pose basis matrix
  E: (66, 54)     float   # inverse basis matrix
  parents: (21,)  int     # skeleton parent indices

Optional key:
  components: (N,) int    # actor-component IDs for LOCO exclusion (defaults to arange(N))

Usage:
  python code/build_bank.py --input /path/to/your_data.npz --output final_model/motion_bank.npz
"""
import argparse
from pathlib import Path
from types import SimpleNamespace
import numpy as np

import audit as m
import activity_prior as ap
from kinematics import PhysicalCodec, names


def main():
    parser = argparse.ArgumentParser(description="Build motion_bank.npz for Motion Micro")
    parser.add_argument("--input", required=True, help="Path to preprocessed .npz file")
    parser.add_argument("--output", default="final_model/motion_bank.npz", help="Output motion_bank.npz path")
    args = parser.parse_args()

    in_path = Path(args.input)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with np.load(in_path, allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}

    required = ("q", "a", "o", "B", "E", "parents")
    missing = [k for k in required if k not in d]
    if missing:
        raise KeyError(f"입력 파일에 필수 키가 없습니다: {missing}")

    for k in ("q", "a", "o"):
        d[k] = d[k].astype(float)
    if "components" not in d:
        d["components"] = np.arange(len(d["q"]), dtype=np.int32)

    m.codec = PhysicalCodec(SimpleNamespace(
        B=d["B"].astype(float),
        E=d["E"].astype(float),
        sk=SimpleNamespace(names=names, parents=d["parents"].tolist()),
    ))

    bank = ap.extract_bank(d)
    blob = ap.export_motion_bank(d, bank)
    out_path.write_bytes(blob)
    print(f"생성 완료: {out_path} ({len(blob) / (1024 * 1024):.2f} MB, clips={len(d['q'])})")


if __name__ == "__main__":
    main()
