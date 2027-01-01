# -*- coding: utf-8 -*-
r"""对 merge_lora.py 产出的 merged 目录做抽样推理（情境与训练一致）。

训练时只把 ref 音频的 speaker embedding 塞进位置 6（无 ref_code / 无 ref_text 前缀），
所以这里默认 x_vector_only_mode=True；--icl 才走 ICL（需 --ref-text）。
用法：
  python infer_lora_merged.py --model runs\lora_xxx\merged_e1 \
      --ref-audio 慵懒_C_seed7.wav --texts-file eval_texts.txt --out-dir runs\lora_xxx\eval_e1 --seed 42
  （--texts-file 每行一句；也可反复传 --text "..."）
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, help="merged 目录（或 base 目录做对照）")
ap.add_argument("--ref-audio", required=True)
ap.add_argument("--ref-text", default=None)
ap.add_argument("--text", action="append", default=[])
ap.add_argument("--texts-file", default=None)
ap.add_argument("--out-dir", required=True)
ap.add_argument("--language", default="Chinese")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--temperature", type=float, default=1.0)
ap.add_argument("--top-k", type=int, default=50)
ap.add_argument("--top-p", type=float, default=0.95)
ap.add_argument("--repetition-penalty", type=float, default=1.05)
ap.add_argument("--max-new-tokens", type=int, default=2048)
ap.add_argument("--icl", action="store_true", help="默认关：x_vector_only_mode=True（与训练条件一致）")
ap.add_argument("--non-streaming", action="store_true")
a = ap.parse_args()

texts = list(a.text)
if a.texts_file:
    with open(a.texts_file, encoding="utf-8") as f:
        texts += [ln.strip() for ln in f if ln.strip()]
if not texts:
    raise SystemExit("没有待合成文本：--text 或 --texts-file")

out_dir = Path(a.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)

from qwen_tts import Qwen3TTSModel

t0 = time.time()
model = Qwen3TTSModel.from_pretrained(
    a.model, device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa"
)
print("[eval] loaded %s in %.1fs" % (a.model, time.time() - t0), flush=True)

xvec = not a.icl
if a.icl and not a.ref_text:
    raise SystemExit("--icl 需要 --ref-text")
items = model.create_voice_clone_prompt(
    ref_audio=a.ref_audio, ref_text=a.ref_text, x_vector_only_mode=xvec
)
print("[eval] prompt mode=%s items=%d" % ("icl" if a.icl else "x_vector", len(items)), flush=True)

for i, text in enumerate(texts):
    out = out_dir / ("%02d_s%d.wav" % (i + 1, a.seed))
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    t1 = time.time()
    wavs, sr = model.generate_voice_clone(
        text=text,
        language=a.language,
        voice_clone_prompt=items,
        non_streaming_mode=a.non_streaming,
        do_sample=True,
        temperature=a.temperature,
        top_k=a.top_k,
        top_p=a.top_p,
        repetition_penalty=a.repetition_penalty,
        max_new_tokens=a.max_new_tokens,
    )
    w = np.asarray(wavs[0], dtype=np.float32)
    rms = float(np.sqrt(np.mean(w.astype(np.float64) ** 2)))
    peak = float(np.abs(w).max())
    full = int((np.abs(w) >= 0.999).sum())
    sf.write(str(out), w, sr, subtype="PCM_16")
    print("[eval] %02d %.2fs peak=%.3f rms=%.1fdBFS full=%d gen=%.1fs -> %s | %s"
          % (i + 1, len(w) / float(sr), peak, 20 * np.log10(rms + 1e-12), full, time.time() - t1, out.name, text), flush=True)
