# -*- coding: utf-8 -*-
"""Qwen3-TTS-12Hz-1.7B-Base 最小 LoRA 训练器（不依赖 peft / bitsandbytes）。

基线：QwenLM/Qwen3-TTS @ 022e286 的 finetuning/sft_12hz.py + finetuning/dataset.py。
相对官方的修正：
  [F1] talker 不再传 labels（官方 labels[:,1:] + HF ForCausalLMLoss 内部再 shift 一次 = 双重 shift）
  [F2] 文本嵌入先过 model.talker.text_projection（官方漏掉；1.7B 上 dim 相同所以不报错，静默算错）
  [F3] sub-talker loss 也改成手写 cross_entropy（官方 forward_sub_talker_finetune 内部仍走 ForCausalLMLoss）
  [F4] 默认 lr 走低档；24kHz 由官方 dataset.py 的 assert 保证
  [F5] speaker_encoder 输入 dtype 取 base 权重 dtype（不能用 next(model.parameters())，LoRA 参数 fp32 排最前）
补充（核验时发现）：
  [N1] sub-talker 的条件 hidden 位置：推理侧 sub-talker 取"产出 c_t 的那一步 hidden"(t-1 位) + embed(c_t)，
       官方 sft_12hz.py 取 t 位(hidden 已吃过 c_t 全部 16 组嵌入，存在泄漏/错位)；本脚本默认 prev
       (= hidden[codec_mask[:, 1:]]，与 instavar 补丁一致)，可用 --sub_align same 回落到官方写法。
LoRA：本文件自带 LoRALinear（venv 里没有 peft，且不允许改环境）。
"""
import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
# 官方 QwenLM/Qwen3-TTS 仓库的 finetuning 目录（需含 dataset.py / prepare_data.py）。
# 默认 <repo>/third_party/qwen3-tts-upstream/finetuning；也可用环境变量 QWEN3_TTS_FINETUNE_DIR 指定。
DEFAULT_FINETUNE_DIR = os.environ.get(
    "QWEN3_TTS_FINETUNE_DIR",
    os.path.join(REPO_ROOT, "third_party", "qwen3-tts-upstream", "finetuning"),
)
sys.path.insert(0, DEFAULT_FINETUNE_DIR)

from dataset import TTSDataset  # noqa: E402  (upstream finetuning/dataset.py)
from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel  # noqa: E402
from transformers import AutoConfig  # noqa: E402


class LoRALinear(nn.Module):
    """y = W x + (alpha/r) * B A x ；base 冻结，LoRA 参数 fp32。"""

    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.dropout_p = float(dropout)
        self.scale = float(alpha) / float(r)

    def forward(self, x):
        out = self.base(x)
        h = F.dropout(x, p=self.dropout_p, training=self.training) if self.dropout_p > 0 else x
        h = h.to(torch.float32)
        delta = F.linear(F.linear(h, self.lora_A), self.lora_B) * self.scale
        return out + delta.to(out.dtype)


def inject_lora(model, targets, r, alpha, dropout, include_code_predictor=False):
    prefixes = ["talker.model.layers."]
    if include_code_predictor:
        prefixes.append("talker.code_predictor.model.layers.")
    wrapped = []
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if not isinstance(child, nn.Linear) or child_name not in targets:
                continue
            full = (name + "." + child_name) if name else child_name
            if not any(full.startswith(p) for p in prefixes):
                continue
            setattr(module, child_name, LoRALinear(child, r, alpha, dropout))
            wrapped.append(full + ".weight")
    return wrapped


def compute_loss(model, batch, sub_w, sub_align="same"):
    input_ids = batch["input_ids"]          # (B,T,2)
    codec_ids = batch["codec_ids"]          # (B,T,16)
    ref_mels = batch["ref_mels"]
    tem = batch["text_embedding_mask"]      # (B,T,1)
    cem = batch["codec_embedding_mask"]
    attn = batch["attention_mask"]
    c0l = batch["codec_0_labels"]
    cmask = batch["codec_mask"]

    n_cg = int(model.config.talker_config.num_code_groups)
    # [F5] 不要用 next(model.parameters()).dtype：注入 LoRA 后 named_parameters 首位可能是 fp32 的 lora_A，
    # 会把 ref_mels 留在 fp32 → speaker_encoder 的 conv1d 与 bf16 权重 dtype 冲突
    # (RuntimeError: Input type (float) and bias type (c10::BFloat16) should be the same)。
    # 取 base 权重 dtype；推理侧 extract_speaker_embedding 也是按 model.dtype(bf16) 过 speaker_encoder。
    base_w = model.speaker_encoder.fc.weight
    dtype = base_w.dtype

    with torch.no_grad():
        spk = model.speaker_encoder(ref_mels.to(device=base_w.device, dtype=dtype)).detach()   # (B, 2048)

    t_emb = model.talker.model.text_embedding(input_ids[:, :, 0])
    t_emb = model.talker.text_projection(t_emb)                          # [F2]
    t_emb = t_emb * tem
    c_emb = model.talker.model.codec_embedding(input_ids[:, :, 1]) * cem
    c_emb[:, 6, :] = spk.to(c_emb.dtype)

    emb = t_emb + c_emb
    code_pred = model.talker.code_predictor
    for i in range(1, n_cg):
        e = code_pred.get_input_embeddings()[i - 1](codec_ids[:, :, i])
        emb = emb + e * cmask.unsqueeze(-1)

    out = model.talker(
        inputs_embeds=emb[:, :-1, :],
        attention_mask=attn[:, :-1],
        labels=None,                                                     # [F1]
        output_hidden_states=True,
        use_cache=False,
    )
    logits = out.logits                                                  # (B,T-1,3072)
    targets = c0l[:, 1:]
    loss0 = F.cross_entropy(
        logits.float().reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        ignore_index=-100,
    )

    hidden = out.hidden_states[0][-1]                                    # (B,T-1,2048)
    if sub_align == "prev":
        sel = torch.zeros_like(cmask)
        sel[:, :-1] = cmask[:, 1:]
        sub_h = hidden[sel[:, :-1]]
    else:
        sub_h = hidden[cmask[:, :-1]]
    sub_ids = codec_ids[cmask]
    if sub_h.numel() == 0:
        zero = torch.zeros((), device=loss0.device, dtype=loss0.dtype)
        return loss0, loss0, zero

    parts = [sub_h.unsqueeze(1)]
    for i in range(n_cg - 1):
        if i == 0:
            parts.append(model.talker.get_input_embeddings()(sub_ids[:, :1]))
        else:
            parts.append(code_pred.get_input_embeddings()[i - 1](sub_ids[:, i:i + 1]))
    sub_in = torch.cat(parts, dim=1)
    sub_out = code_pred.forward_finetune(inputs_embeds=sub_in, labels=None)  # [F3]
    sub_logits = sub_out.logits                                          # (N,15,2048)
    loss_sub = F.cross_entropy(
        sub_logits.float().reshape(-1, sub_logits.size(-1)),
        sub_ids[:, 1:].reshape(-1),
        ignore_index=-100,
    )
    return loss0 + float(sub_w) * loss_sub, loss0, loss_sub


def save_adapter(model, out_dir, meta, cfg):
    os.makedirs(out_dir, exist_ok=True)
    from safetensors.torch import save_file
    sd = {}
    for n, p in model.named_parameters():
        if "lora_A" in n or "lora_B" in n:
            sd[n] = p.detach().to("cpu").to(torch.float32).contiguous()
    save_file(sd, os.path.join(out_dir, "adapter.safetensors"))
    acfg = dict(cfg["lora"])
    acfg.update({
        "base_model": meta["base_model"],
        "alpha": meta["alpha"],
        "r": meta["r"],
        "dropout": meta["dropout"],
        "scale": meta["alpha"] / meta["r"],
        "epoch": meta["epoch"],
        "global_step": meta["global_step"],
    })
    with open(os.path.join(out_dir, "adapter_config.json"), "w", encoding="utf-8") as f:
        json.dump(acfg, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "train_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print("[save] adapter -> %s  (params=%d)" % (out_dir, len(sd)), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(HERE, "lora_config.json"))
    ap.add_argument("--base_model", default=None)
    ap.add_argument("--train_jsonl", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--r", type=int, default=None)
    ap.add_argument("--alpha", type=int, default=None)
    ap.add_argument("--dropout", type=float, default=None)
    ap.add_argument("--include_code_predictor", action="store_true")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--grad_accum", type=int, default=None)
    ap.add_argument("--max_steps", type=int, default=0, help=">0 只看这么多优化步（smoke）")
    ap.add_argument("--max_rows", type=int, default=0, help=">0 只用前 N 条（smoke）")
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--sub_loss_weight", type=float, default=None)
    ap.add_argument("--sub_align", choices=["same", "prev"], default=None, help="sub-talker 条件 hidden 与 codec 的位置对齐；默认 prev（推理一致）")
    ap.add_argument("--log_every", type=int, default=10)
    args = ap.parse_args()

    cfg = json.load(open(args.config, encoding="utf-8"))
    base_model = args.base_model or cfg["base_model"]
    r = args.r or cfg["lora"]["r"]
    alpha = args.alpha or cfg["lora"]["alpha"]
    dropout = cfg["lora"]["dropout"] if args.dropout is None else args.dropout
    targets = set(cfg["lora"]["targets"])
    inc_cp = bool(args.include_code_predictor or cfg["lora"].get("include_code_predictor", False))
    lr = args.lr or cfg["optim"]["lr"]
    wd = cfg["optim"]["weight_decay"]
    warmup_ratio = cfg["optim"]["warmup_ratio"]
    max_norm = cfg["optim"]["max_grad_norm"]
    epochs = args.epochs or cfg["training"]["epochs"]
    bs = args.batch_size or cfg["training"]["batch_size"]
    grad_accum = args.grad_accum or cfg["training"]["grad_accum"]
    sub_w = cfg["training"]["sub_loss_weight"] if args.sub_loss_weight is None else args.sub_loss_weight
    sub_align = args.sub_align or cfg["training"].get("sub_align", "prev")
    seed = cfg["training"]["seed"] if args.seed is None else args.seed
    grad_ckpt = bool(args.grad_ckpt or cfg["training"].get("gradient_checkpointing", False))

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False

    rows = [json.loads(l) for l in open(args.train_jsonl, encoding="utf-8") if l.strip()]
    if not rows or "audio_codes" not in rows[0]:
        sys.exit("[ERR] train_jsonl 里没有 audio_codes；先跑官方 prepare_data.py 抽码")
    if args.max_rows and args.max_rows > 0:
        rows = rows[: args.max_rows]
    print("[data] %d rows" % len(rows), flush=True)

    t0 = time.time()
    tts = Qwen3TTSModel.from_pretrained(
        base_model,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model = tts.model.to("cuda:0")
    processor = tts.processor
    print("[load] %.1fs  cuda mem=%.2fGB" % (time.time() - t0, torch.cuda.memory_allocated() / 2**30), flush=True)

    for p in model.parameters():
        p.requires_grad_(False)
    wrapped = inject_lora(model, targets, r, alpha, dropout, inc_cp)
    trainable = [p for n, p in model.named_parameters() if ("lora_A" in n or "lora_B" in n)]
    n_train = sum(p.numel() for p in trainable)
    print("[lora] wrapped=%d trainable_params=%.2fM" % (len(wrapped), n_train / 1e6), flush=True)
    if not wrapped:
        sys.exit("[ERR] 没有匹配到任何目标层，检查 targets/前缀")

    if grad_ckpt:
        gc_targets = [model.talker.model]
        if inc_cp:
            gc_targets.append(model.talker.code_predictor.model)
        for m in gc_targets:
            if getattr(m, "supports_gradient_checkpointing", False):
                m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            else:
                for s in m.modules():
                    if hasattr(s, "gradient_checkpointing"):
                        s.gradient_checkpointing = True
        n_gc = sum(1 for s in model.modules() if getattr(s, "gradient_checkpointing", False))
        print("[cfg] gradient_checkpointing=True layers=%d" % n_gc, flush=True)

    tcfg = AutoConfig.from_pretrained(base_model)
    ds = TTSDataset(rows, processor, tcfg)
    g = torch.Generator().manual_seed(seed)
    loader = DataLoader(ds, batch_size=bs, shuffle=True, collate_fn=ds.collate_fn, generator=g, num_workers=0)

    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=wd, betas=(0.9, 0.999))
    steps_per_epoch = max(1, (len(loader) + grad_accum - 1) // grad_accum)
    total_opt = steps_per_epoch * epochs if not args.max_steps else args.max_steps
    warmup = int(total_opt * warmup_ratio)

    def set_lr(step):
        if step < warmup:
            mult = (step + 1) / max(1, warmup)
        else:
            prog = (step - warmup) / max(1, total_opt - warmup)
            mult = 0.1 + 0.45 * (1 + math.cos(math.pi * min(1.0, prog)))
        for grp in opt.param_groups:
            grp["lr"] = lr * mult

    device = torch.device("cuda:0")
    model.train()
    opt.zero_grad()
    global_step = 0
    accum = 0
    stop = False
    epoch = 0
    last_meta = None
    while epoch < epochs and not stop:
        epoch += 1
        ep_t0 = time.time()
        for batch in loader:
            batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            loss, l0, ls = compute_loss(model, batch, sub_w, sub_align)
            if not torch.isfinite(loss):
                print("[warn] non-finite loss at step %d, skip batch" % global_step, flush=True)
                opt.zero_grad()
                accum = 0
                continue
            (loss / grad_accum).backward()
            accum += 1
            if accum >= grad_accum:
                gn = torch.nn.utils.clip_grad_norm_(trainable, max_norm)
                opt.step()
                opt.zero_grad()
                accum = 0
                global_step += 1
                set_lr(global_step)
                if global_step % args.log_every == 0 or global_step <= 3:
                    print("[step %d] loss=%.4f l0=%.4f lsub=%.4f lr=%.2e gnorm=%.2f mem=%.2fGB"
                          % (global_step, loss.item(), l0.item(), ls.item(),
                             opt.param_groups[0]["lr"], float(gn), torch.cuda.max_memory_allocated() / 2**30),
                          flush=True)
                last_meta = {"loss": float(loss.item()), "l0": float(l0.item()), "lsub": float(ls.item())}
                if args.max_steps and global_step >= args.max_steps:
                    stop = True
                    break
        print("[epoch %d] done in %.1fs  steps=%d" % (epoch, time.time() - ep_t0, global_step), flush=True)
        out_dir = os.path.join(args.output_dir, "epoch%d" % epoch)
        meta = {
            "base_model": base_model, "r": r, "alpha": alpha, "dropout": dropout, "lr": lr,
            "epoch": epoch, "global_step": global_step, "partial": stop,
            "train_jsonl": os.path.abspath(args.train_jsonl), "rows": len(rows),
            "grad_accum": grad_accum, "batch_size": bs, "seed": seed,
            "sub_align": sub_align,
            "last": last_meta,
        }
        save_adapter(model, out_dir, meta, cfg)

    print("[done] steps=%d peak_mem=%.2fGB" % (global_step, torch.cuda.max_memory_allocated() / 2**30), flush=True)


if __name__ == "__main__":
    main()
