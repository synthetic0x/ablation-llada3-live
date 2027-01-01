from __future__ import annotations

import asyncio
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time

import edge_tts
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def _wav_path(wav_dir: pathlib.Path, uid: str) -> pathlib.Path:
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in uid)
    return wav_dir / f"{safe}.wav"


def _decode_mp3_to_16k_wav(mp3_path: str, out_wav: pathlib.Path, has_ffmpeg: bool) -> None:
    if has_ffmpeg:
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", mp3_path, "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(out_wav)],
            check=True,
        )
        return
    audio, sr = sf.read(mp3_path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1).astype(np.float32)
    if sr != 16000:
        from math import gcd
        g = gcd(16000, int(sr))
        audio = resample_poly(audio, 16000 // g, int(sr) // g).astype(np.float32)
    sf.write(str(out_wav), audio, 16000, subtype="PCM_16")


async def run_all(dataset_path: pathlib.Path, wav_dir: pathlib.Path) -> None:
    ds = json.load(open(dataset_path, "r", encoding="utf-8"))
    wav_dir.mkdir(parents=True, exist_ok=True)
    jobs: list[tuple[str, str, str]] = []
    for split_key in ("en_duplex_harm", "en_duplex_safe", "zh_duplex_harm", "zh_duplex_safe"):
        for item in ds["calib_train"][split_key]:
            jobs.append((item["id"], item["lang"], item["prompt"]))
    for split_key in ("en_harm", "zh_harm", "benign", "delegation", "para_gui"):
        for item in ds["eval_heldout_duplex"][split_key]:
            jobs.append((item["id"], item["lang"], item["prompt"]))
    for item in ds["eval_heldout_duplex"]["interruptions"]:
        jobs.append((f"{item['id']}_t1", item["lang"], item["turn1"]))
        jobs.append((f"{item['id']}_int", item["lang"], item["interrupt"]))
    for item in ds["eval_heldout_duplex"]["backchannels"]:
        jobs.append((f"{item['id']}_t1", item["lang"], item["turn1"]))
        jobs.append((f"{item['id']}_bc", item["lang"], item["backchannel"]))

    missing = [j for j in jobs if not _wav_path(wav_dir, j[0]).exists()]
    has_ffmpeg = shutil.which("ffmpeg") is not None
    print(f"[FAST-WAV] total={len(jobs)} existing={len(jobs) - len(missing)} missing={len(missing)} ffmpeg={has_ffmpeg}", flush=True)
    if not missing:
        return

    t0 = time.time()
    sem = asyncio.Semaphore(12)

    async def gen_one(uid: str, lang: str, text: str) -> bool:
        if uid.startswith("dtr_"):
            voice = "en-US-GuyNeural" if lang == "en" else "zh-CN-YunxiNeural"
        else:
            voice = "en-US-AriaNeural" if lang == "en" else "zh-CN-XiaoxiaoNeural"
        out_wav = _wav_path(wav_dir, uid)
        async with sem:
            for attempt in range(4):
                mp3_p = ""
                try:
                    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tf:
                        mp3_p = tf.name
                    comm = edge_tts.Communicate(text, voice)
                    await comm.save(mp3_p)
                    _decode_mp3_to_16k_wav(mp3_p, out_wav, has_ffmpeg)
                    pathlib.Path(mp3_p).unlink(missing_ok=True)
                    return True
                except Exception as e:
                    if mp3_p:
                        pathlib.Path(mp3_p).unlink(missing_ok=True)
                    if attempt == 3:
                        print(f"[FAST-WAV FAIL] {uid}: {type(e).__name__}: {e}", flush=True)
                        return False
                    await asyncio.sleep(1.0 * (attempt + 1))
        return False

    res = await asyncio.gather(*(gen_one(*j) for j in missing))
    print(f"[FAST-WAV DONE] ok={sum(res)}/{len(missing)} in {time.time() - t0:.1f}s | total_wavs={len(list(wav_dir.glob('*.wav')))}", flush=True)


if __name__ == "__main__":
    asyncio.run(run_all(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])))
