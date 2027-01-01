# -*- coding: utf-8 -*-
r"""把 eval 下若干组的 wav 整理成试听包（原始 + 等响），按 EV 命名便于同句配对听。

用法:
  python tools/make_trial_pack.py --eval-dir runs/exp/eval --texts-jsonl examples/eval_texts_16.jsonl \
      --groups e1_rseed23,e2_rseed23,base_rseed23 --out trial_pack [--target-db -23]
输出:
  trial_pack/原始/<group>/EV01_日常_<group>.wav
  trial_pack/等响/<group>/EV01_日常_<group>.wav
等响：逐条全段 RMS 归一到 --target-db；若峰值超过 0.98 再整体压回（不引入削波）。
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True, help="含 <group>/01_s42.wav ... 的目录")
    ap.add_argument("--texts-jsonl", required=True)
    ap.add_argument("--groups", required=True, help="逗号分隔，如 e1_rseed23,e2_rseed23,base_rseed23")
    ap.add_argument("--out", required=True)
    ap.add_argument("--target-db", type=float, default=-23.0)
    a = ap.parse_args()

    ev = [json.loads(l) for l in Path(a.texts_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    groups = [g.strip() for g in a.groups.split(",") if g.strip()]
    out = Path(a.out)
    target = 10 ** (a.target_db / 20)

    made = 0
    missing = []
    max_pk = 0.0
    for g in groups:
        src_dir = Path(a.eval_dir) / g
        (out / "原始" / g).mkdir(parents=True, exist_ok=True)
        (out / "等响" / g).mkdir(parents=True, exist_ok=True)
        for i, it in enumerate(ev, 1):
            cands = sorted(src_dir.glob("%02d_s*.wav" % i))
            if not cands:
                missing.append("%s/%02d" % (g, i))
                continue
            src = cands[0]
            name = "%s_%s_%s.wav" % (it["id"], it.get("category", ""), g)
            shutil.copy2(src, out / "原始" / g / name)
            x, sr = sf.read(str(src), dtype="float64")
            if x.ndim > 1:
                x = x.mean(axis=1)
            rms = float(np.sqrt(np.mean(x ** 2)))
            y = x * (target / rms) if rms > 0 else x
            pk = float(np.abs(y).max())
            if pk > 0.98:
                y = y * (0.98 / pk)
                pk = 0.98
            max_pk = max(max_pk, pk)
            sf.write(str(out / "等响" / g / name), y.astype("float32"), sr, subtype="PCM_16")
            made += 1
    print("[trial] wrote %d wav x2 (原始/等响) under %s; max peak after loudness match=%.3f; missing=%d"
          % (made, out, max_pk, len(missing)))
    if missing:
        print("[trial] missing:", missing[:10])


if __name__ == "__main__":
    main()
