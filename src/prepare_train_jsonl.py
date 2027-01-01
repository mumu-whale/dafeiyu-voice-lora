# -*- coding: utf-8 -*-
"""把 02_语料/train_v1.jsonl（轻语）+ 03_训练/有声混训_48（有声正则项）转成官方 finetuning 流程需要的 train_raw.jsonl。

官方 prepare_data.py 需要每行有 audio / text / ref_audio 三个字段（再多字段会原样保留）。
本脚本做的事：
  1) 轻语 185：audio 相对路径 → 绝对路径；ref_audio = --ref-audio（03_哄睡_seed23，语料自身的生成参考）；
  2) 有声混训（可选）：读 生成记录.json 的 items（只要 ok=true 且 wav 存在），
     ref_audio = --mix-ref-audio（默认取生成记录里的 ref，即 06 定版参考音）；
     注意：两类数据 ref_audio 不同是有意为之（各自用自己生成时的参考音做 speaker embedding 条件），不要统一；
  3) 校验文件存在、采样率 24 kHz（官方 dataset.py 会 assert sr == 24000）；
  4) 输出 stats（条数/时长/缺失/混比）到同目录 .stats.json。
不跑模型、不改原 jsonl/wav。
"""
import argparse
import json
import os
import sys


def canon(s: str) -> str:
    return "".join(ch for ch in s if ch not in " \t\r\n，。？！、…,.?!~～")


def check_ref(path: str, sf, tag: str) -> str:
    path = os.path.abspath(path)
    if not os.path.isfile(path):
        sys.exit("[ERR] %s 参考音不存在: %s" % (tag, path))
    if sf is not None:
        info = sf.info(path)
        if info.samplerate != 24000 or info.channels != 1:
            sys.exit("[ERR] %s 参考音必须是 24kHz 单声道，实际 sr=%d ch=%d: %s" % (tag, info.samplerate, info.channels, path))
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus-dir", required=True, help="02_语料 目录")
    ap.add_argument("--source", default="train_v1.jsonl")
    ap.add_argument("--ref-audio", required=True, help="轻语训练参考音（24kHz 单声道 wav）")
    ap.add_argument("--mix-dir", default=None, help="有声混训目录（含 生成记录.json 与 wav/）；不给就不混")
    ap.add_argument("--mix-record", default="生成记录.json")
    ap.add_argument("--mix-ref-audio", default=None, help="有声混训用的参考音；默认取生成记录.json 的 ref")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help=">0 时只取 N 条（smoke 用；有混训时按实际混比两边都取几条）")
    args = ap.parse_args()

    try:
        import soundfile as sf
    except ImportError:
        sf = None

    ref = check_ref(args.ref_audio, sf, "轻语")
    src_path = os.path.join(args.corpus_dir, args.source)
    light = [json.loads(l) for l in open(src_path, encoding="utf-8") if l.strip()]

    mix_items, mix_ref, mix_dir = [], None, None
    if args.mix_dir:
        mix_dir = os.path.abspath(args.mix_dir)
        rec_path = os.path.join(mix_dir, args.mix_record)
        if not os.path.isfile(rec_path):
            sys.exit("[ERR] 有声混训记录不存在: %s" % rec_path)
        rec = json.load(open(rec_path, encoding="utf-8"))
        items = rec.get("items", [])
        mix_ref = check_ref(args.mix_ref_audio or rec.get("ref") or "", sf, "有声混训")
        for it in items:
            if not it.get("ok", True):
                continue
            fp = it.get("file") or ""
            audio = fp if os.path.isabs(fp) else os.path.join(mix_dir, "wav", fp)
            mix_items.append({"raw": it, "audio": os.path.abspath(audio)})

    # smoke：按混比各取几条
    if args.limit and args.limit > 0:
        if mix_items:
            ratio = len(mix_items) / float(len(light) + len(mix_items))
            n_mix = max(1, int(round(args.limit * ratio)))
            n_mix = min(n_mix, len(mix_items), args.limit)
            light = light[: args.limit - n_mix]
            mix_items = mix_items[:n_mix]
        else:
            light = light[: args.limit]

    out_rows, missing, bad_sr = [], [], []
    for r in light:
        audio = r["audio"]
        if not os.path.isabs(audio):
            audio = os.path.join(args.corpus_dir, audio)
        audio = os.path.abspath(audio)
        if not os.path.isfile(audio):
            missing.append(audio)
            continue
        if sf is not None:
            inf = sf.info(audio)
            if inf.samplerate != 24000:
                bad_sr.append((audio, inf.samplerate))
                continue
        item = dict(r)
        item["audio"] = audio
        item["ref_audio"] = ref
        item["source"] = "whisper"
        out_rows.append(item)

    n_light = len(out_rows)
    n_mix = 0
    for ent in mix_items:
        it, audio = ent["raw"], ent["audio"]
        if not os.path.isfile(audio):
            missing.append(audio)
            continue
        if sf is not None:
            inf = sf.info(audio)
            if inf.samplerate != 24000:
                bad_sr.append((audio, inf.samplerate))
                continue
        out_rows.append({
            "id": it.get("id"),
            "audio": audio,
            "text": it["text"],
            "language": "Chinese",
            "category": it.get("category", "有声混训"),
            "seed": it.get("seed"),
            "dur_s": it.get("dur_s"),
            "ref_audio": mix_ref,
            "source": "voiced_mix",
        })
        n_mix += 1

    # 文本去重检查（只告警，不删）
    overlap = sorted({canon(r["text"]) for r in out_rows if r.get("source") == "whisper"} &
                     {canon(r["text"]) for r in out_rows if r.get("source") == "voiced_mix"})

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for it in out_rows:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    s_light = sum(float(r.get("dur_s", 0) or 0) for r in out_rows if r.get("source") == "whisper")
    s_mix = sum(float(r.get("dur_s", 0) or 0) for r in out_rows if r.get("source") == "voiced_mix")
    n_tot = len(out_rows)
    stats = {
        "source": src_path,
        "n_in_light": len(light),
        "n_in_mix": len(mix_items),
        "n_out": n_tot,
        "n_light": n_light,
        "n_mix": n_mix,
        "mix_ratio_rows": round(n_mix / n_tot, 4) if n_tot else 0.0,
        "mix_ratio_sec": round(s_mix / (s_light + s_mix), 4) if (s_light + s_mix) else 0.0,
        "missing": len(missing),
        "bad_sr": len(bad_sr),
        "total_s": round(s_light + s_mix, 1),
        "total_s_light": round(s_light, 1),
        "total_s_mix": round(s_mix, 1),
        "ref_audio_light": ref,
        "ref_audio_mix": mix_ref,
        "mix_dir": mix_dir,
        "text_overlap": len(overlap),
        "out": os.path.abspath(args.out),
    }
    with open(args.out + ".stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False))
    if missing:
        print("[WARN] missing %d, e.g. %s" % (len(missing), missing[:3]))
    if bad_sr:
        print("[WARN] non-24k %d, e.g. %s" % (len(bad_sr), bad_sr[:2]))
    if overlap:
        print("[WARN] light/mix 文本重叠 %d 条" % len(overlap))


if __name__ == "__main__":
    main()
