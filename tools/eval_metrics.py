# -*- coding: utf-8 -*-
"""Held-out 客观指标（只做旁证与异常警报，不替代人耳听感）。

每条 wav 算：时长 / 语速 / voiced_ratio / ACF 峰值中位 / 谱平坦度 / 高频占比 / 尾音 / 峰值 / 削波，
可选合入 faster-whisper 回听（asr.json）算 CER。

用法（在仓库根目录，用装好 numpy/soundfile 的环境）:
  python tools/eval_metrics.py --wav-dir runs/exp/eval/e2_rseed23 \
      --texts-jsonl examples/eval_texts_16.jsonl
wav 命名约定：01_s42.wav … 16_s42.wav（与 src/infer_lora_merged.py 输出一致，按 texts-jsonl 行序）。
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import soundfile as sf


def lev(a, b):
    if not a:
        return len(b)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def clean(z):
    """只保留汉字，用于 CER（标点/英文不参与）。"""
    return "".join(re.findall(r"[\u4e00-\u9fff]", z or ""))


def acf_metrics(x, sr, n=1024, hop=160):
    """自相关峰 → 浊音比。voiced=(能量>-45dB)&(ACF峰>=0.45)；基频搜索 120–600Hz。"""
    win = np.hanning(n)
    lag_lo, lag_hi = int(sr / 600), int(sr / 120)
    idx = np.arange(0, len(x) - n, hop)
    if len(idx) < 5:
        return None
    fr = np.stack([x[i : i + n] * win for i in idx])
    e = np.sqrt(np.mean(fr ** 2, axis=1) + 1e-20)
    edb = 20 * np.log10(e)
    X = np.fft.rfft(fr, axis=1)
    P = np.abs(X) ** 2
    r = np.fft.irfft(P, n=n, axis=1)
    r0 = np.abs(r[:, :1]) + 1e-12
    lags = np.arange(lag_lo, lag_hi)
    corr = (n - lags) / n
    acf = r[:, lag_lo:lag_hi] / r0 / corr[None, :]
    peak = acf.max(axis=1)
    voiced = (edb > -45) & (peak >= 0.45)
    return {
        "frames": int(len(idx)),
        "voiced_ratio": round(float(voiced.mean()), 4),
        "acf_peak_median": round(float(np.median(peak)), 4),
        "acf_peak_median_voiced": round(float(np.median(peak[voiced])), 4) if voiced.any() else None,
        "energy_db_p10": round(float(np.percentile(edb, 10)), 2),
        "energy_db_median": round(float(np.median(edb)), 2),
        "first_voiced_s": round(float(idx[np.argmax(edb > -45)] / sr), 3) if (edb > -45).any() else None,
    }


def spec_metrics(x, sr, n=1024, hop=160):
    win = np.hanning(n)
    idx = np.arange(0, len(x) - n, hop)
    fr = np.stack([x[i : i + n] * win for i in idx])
    e = np.sqrt(np.mean(fr ** 2, axis=1) + 1e-20)
    keep = e > 10 ** (-45 / 20)
    if keep.sum() < 5:
        return None
    P = np.abs(np.fft.rfft(fr[keep], axis=1)) ** 2
    f = np.fft.rfftfreq(n, 1.0 / sr)
    tot = P.sum(axis=1) + 1e-20
    hf = P[:, f >= 4000].sum(axis=1) / tot
    band = (f >= 100) & (f <= 8000)
    Pb = P[:, band] + 1e-20
    flat = np.exp(np.mean(np.log(Pb), axis=1)) / np.mean(Pb, axis=1)
    return {
        "hf_ratio_db": round(float(10 * np.log10(np.mean(hf) + 1e-20)), 2),
        "flatness_median": round(float(np.median(flat)), 4),
        "flatness_p10": round(float(np.percentile(flat, 10)), 4),
    }


def tail_metrics(x, sr):
    def rms_db(seg):
        return round(float(20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-12)), 2)

    whole = rms_db(x)
    return {
        "rms_dbfs": whole,
        "tail60ms_db": rms_db(x[-int(0.06 * sr):]),
        "tail10ms_db": rms_db(x[-int(0.01 * sr):]),
        "tail60_vs_whole_db": round(rms_db(x[-int(0.06 * sr):]) - whole, 2),
        "peak": round(float(np.abs(x).max()), 4),
        "clip_samples": int((np.abs(x) >= 0.999).sum()),
        "dur_s": round(len(x) / float(sr), 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav-dir", required=True)
    ap.add_argument("--texts-jsonl", required=True, help="每行 {id, category, text}")
    ap.add_argument("--out", default=None, help="默认 <wav-dir>/metrics.json")
    ap.add_argument("--asr-json", default=None, help="默认 <wav-dir>/asr.json（若存在）")
    a = ap.parse_args()

    wav_dir = Path(a.wav_dir)
    out_json = Path(a.out) if a.out else wav_dir / "metrics.json"
    items = [json.loads(l) for l in Path(a.texts_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    asr_p = Path(a.asr_json) if a.asr_json else wav_dir / "asr.json"
    asr = json.loads(asr_p.read_text(encoding="utf-8")) if asr_p.exists() else {}

    rows = []
    for i, it in enumerate(items, 1):
        for p in sorted(wav_dir.glob("%02d_s*.wav" % i)):
            x, sr = sf.read(str(p), dtype="float64", always_2d=False)
            if x.ndim > 1:
                x = x.mean(axis=1)
            if np.abs(x).max() > 1.5:
                x = x / 32768.0
            t = tail_metrics(x, sr)
            acf = acf_metrics(x, sr) or {}
            spec = spec_metrics(x, sr) or {}
            nr = clean(it["text"])
            r = {"file": p.name, "id": it["id"], "category": it.get("category", ""), "text": it["text"], "chars": len(nr)}
            r.update(t)
            r.update(acf)
            r.update(spec)
            r["chars_per_s"] = round(len(nr) / t["dur_s"], 2) if t["dur_s"] else None
            if asr_p.exists():
                hyp = asr.get(p.name, "")
                r["asr"] = hyp
                r["cer"] = round(lev(nr, clean(hyp)) / max(1, len(nr)), 4)
                r["asr_exact"] = (nr == clean(hyp))
            rows.append(r)

    if not rows:
        raise SystemExit("[err] no wav matching NN_s*.wav under %s" % wav_dir)

    def avg(key):
        v = [r[key] for r in rows if r.get(key) is not None]
        return round(float(np.mean(v)), 4) if v else None

    summ = {
        "dir": str(wav_dir),
        "n": len(rows),
        "dur_mean": round(float(np.mean([r["dur_s"] for r in rows])), 2),
        "voiced_mean": avg("voiced_ratio"),
        "acf_median_mean": avg("acf_peak_median"),
        "flatness_mean": avg("flatness_median"),
        "hf_db_mean": avg("hf_ratio_db"),
        "chars_per_s_mean": avg("chars_per_s"),
        "clip_total": int(sum(r["clip_samples"] for r in rows)),
        "peak_max": round(float(max(r["peak"] for r in rows)), 4),
    }
    if asr_p.exists():
        summ["cer_mean"] = avg("cer")
        summ["asr_exact_n"] = int(sum(1 for r in rows if r.get("asr_exact")))
    out = {"summary": summ, "rows": rows}
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    print("[%s] n=%d dur=%.1fs voiced=%.3f acf=%.3f flat=%.4f hf=%.1fdB rate=%.2f clip=%d peakmax=%.3f cer=%s exact=%s"
          % (wav_dir.name, summ["n"], summ["dur_mean"], summ["voiced_mean"] or -1, summ["acf_median_mean"] or -1,
             summ["flatness_mean"] or -1, summ["hf_db_mean"] or 0, summ["chars_per_s_mean"] or 0,
             summ["clip_total"], summ["peak_max"], summ.get("cer_mean"), summ.get("asr_exact_n")))
    print("[written]", out_json)


if __name__ == "__main__":
    main()
