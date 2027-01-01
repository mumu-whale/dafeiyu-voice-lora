# -*- coding: utf-8 -*-
"""把 LoRA adapter 合并回 Base 权重，生成一份可直接给 Qwen3TTSModel.from_pretrained 用的模型目录。

注意：不修改原模型目录，只在 out_dir 下新建；config.json 原样拷贝（tts_model_type 仍是 base），
推理侧继续走 generate_voice_clone（与训练时的条件方式一致：只用 speaker embedding）。
"""
import argparse
import json
import os
import shutil
import sys

import torch
from safetensors.torch import load_file, save_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model", required=True)
    ap.add_argument("--adapter_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    acfg = json.load(open(os.path.join(args.adapter_dir, "adapter_config.json"), encoding="utf-8"))
    r = float(acfg["r"])
    alpha = float(acfg["alpha"])
    scale = alpha / r
    sd = load_file(os.path.join(args.adapter_dir, "adapter.safetensors"))

    if os.path.exists(args.out_dir):
        sys.exit("[ERR] out_dir 已存在，换个目录: %s" % args.out_dir)
    base_abs = os.path.abspath(args.base_model)

    def _ignore(dirpath, names):
        # 只跳过顶层的 base 主权重（稍后写入合并结果）；子目录如 speech_tokenizer/model.safetensors 必须原样复制。
        # 2027-01-01 实跑：旧写法 ignore_patterns("model.safetensors") 会连 speech_tokenizer 的 682MB 权重一起漏掉，
        # 导致 from_pretrained 报找不到 model.safetensors 而加载失败。
        if os.path.abspath(dirpath) != base_abs:
            return []
        return [n for n in names if n == "model.safetensors" or n.endswith(".index.json")]

    shutil.copytree(args.base_model, args.out_dir, ignore=_ignore)
    w = load_file(os.path.join(args.base_model, "model.safetensors"))

    merged = 0
    missing = []
    for k in list(sd.keys()):
        if not k.endswith(".lora_A"):
            continue
        prefix = k[: -len(".lora_A")]
        A = sd[prefix + ".lora_A"].float()
        B = sd[prefix + ".lora_B"].float()
        wk = prefix + ".weight"
        if wk not in w:
            missing.append(wk)
            continue
        base = w[wk]
        delta = (B @ A) * scale
        w[wk] = (base.float() + delta).to(base.dtype)
        merged += 1

    if missing:
        sys.exit("[ERR] adapter 里有 %d 个键在 base 权重里找不到，例如 %s" % (len(missing), missing[:3]))

    save_file(w, os.path.join(args.out_dir, "model.safetensors"))
    info = {
        "base_model": args.base_model, "adapter": args.adapter_dir,
        "r": r, "alpha": alpha, "scale": scale, "merged_weights": merged,
        "note": "config.json 保持 tts_model_type=base；推理用 generate_voice_clone",
    }
    with open(os.path.join(args.out_dir, "merge_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()
