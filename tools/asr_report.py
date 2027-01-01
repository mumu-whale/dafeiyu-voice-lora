# -*- coding: utf-8 -*-
"""对评测目录里的 *_s*.wav 做 faster-whisper 回听，写 asr.json（file -> text），供 eval_metrics.py 算 CER。

用法:
  python tools/asr_report.py --wav-dir runs/exp/eval/e2_rseed23 --model large-v3-turbo
需要: pip install faster-whisper；--device cuda --compute-type float16 可按机器改。
说明: ASR 只做「漏句/重复/胡话」旁证；同音字错不说明模型错。
"""
import argparse
import json
import os
import sysconfig
import time
from pathlib import Path


def setup_windows_cuda_dlls():
    """Windows 下把 venv 里 nvidia cuBLAS/cuDNN 的 DLL 目录加进搜索路径（ctranslate2 加载 cublas64_12.dll 需要）。"""
    if os.name != "nt":
        return
    try:
        sp = Path(sysconfig.get_paths()["purelib"])
    except Exception:
        return
    for d in ("cublas", "cudnn"):
        p = sp / "nvidia" / d / "bin"
        if p.is_dir():
            try:
                os.add_dll_directory(str(p))
            except OSError:
                pass
            os.environ["PATH"] = str(p) + os.pathsep + os.environ.get("PATH", "")


def load_16k(path):
    """读 wav 并重采样到 16 kHz float32 单声道。

    优先用 soundfile+numpy；环境没有 soundfile 时退回 PyAV 重采样（不走 faster-whisper 自带的
    faster_whisper.audio.decode_audio：它对旧版 PyAV 会因 metadata_errors 参数报 TypeError）。
    """
    import numpy as np

    try:
        import soundfile as sf

        x, sr = sf.read(str(path), dtype="float32", always_2d=False)
        if x.ndim > 1:
            x = x.mean(axis=1)
        if sr != 16000:
            n = int(round(len(x) * 16000.0 / sr))
            x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype("float32")
        return x
    except ImportError:
        pass

    import av

    resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=16000)
    raw = bytearray()
    with av.open(str(path), mode="r") as container:
        for frame in container.decode(audio=0):
            frame.pts = None
            for out in resampler.resample(frame):
                raw += out.to_ndarray().tobytes()
        for out in resampler.resample(None):
            raw += out.to_ndarray().tobytes()
    audio = np.frombuffer(bytes(raw), dtype=np.int16).astype(np.float32) / 32768.0
    if audio.size == 0:
        raise RuntimeError("no audio decoded from %s" % path)
    return audio


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav-dir", required=True)
    ap.add_argument("--model", default="large-v3-turbo")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--compute-type", default="float16")
    ap.add_argument("--language", default="zh")
    ap.add_argument("--initial-prompt", default="以下是普通话的句子，请用简体中文转写。")
    a = ap.parse_args()

    setup_windows_cuda_dlls()
    from faster_whisper import WhisperModel

    wav_dir = Path(a.wav_dir)
    outp = wav_dir / "asr.json"
    out = json.loads(outp.read_text(encoding="utf-8")) if outp.exists() else {}
    model = WhisperModel(a.model, device=a.device, compute_type=a.compute_type)
    t0 = time.time()
    files = sorted(wav_dir.glob("*_s*.wav"))
    for i, p in enumerate(files, 1):
        if p.name in out:
            continue
        wav = load_16k(p)
        segs, _info = model.transcribe(
            wav, language=a.language, beam_size=5, temperature=0.0, condition_on_previous_text=False,
            vad_filter=False, initial_prompt=a.initial_prompt,
        )
        txt = "".join(s.text.strip() for s in segs)
        out[p.name] = txt
        print("[asr] %d/%d %s :: %s" % (i, len(files), p.name, txt[:80]), flush=True)
        outp.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[asr] DONE %d in %.1fs -> %s" % (len(out), time.time() - t0, outp), flush=True)


if __name__ == "__main__":
    main()
