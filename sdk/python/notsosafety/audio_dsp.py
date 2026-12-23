"""CPU audio decoding and waveform hazard detection."""
from __future__ import annotations

from dataclasses import dataclass
import io
import math
import os
import shutil
import subprocess
import time
import wave

import numpy as np

JUMPSCARE_HAZARD_LABEL = "hazard/audio_jumpscare"
DEFAULT_SAMPLE_RATE = 16000
DEFAULT_MAX_SECONDS = 600.0
JUMPSCARE_THRESHOLD = 0.75
EARRAPE_THRESHOLD = 0.75


@dataclass(frozen=True)
class DecodedAudio:
    samples: np.ndarray
    sample_rate: int
    duration_s: float
    orig_sample_rate: int
    orig_channels: int


@dataclass(frozen=True)
class AudioHazardResult:
    hazards: tuple[str, ...]
    jumpscare_detected: bool
    jumpscare_score: float
    jumpscare_time_s: float | None
    max_jump_db: float
    dsp_earrape_score: float
    earrape_detected: bool
    peak_dbfs: float
    rms_dbfs: float
    clip_fraction: float
    worst_400ms_rms_dbfs: float
    worst_400ms_clip_fraction: float
    worst_400ms_crest_db: float
    duration_s: float
    elapsed_ms: float


def _resample_linear(samples: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr or samples.size == 0:
        return np.ascontiguousarray(samples, dtype=np.float32)
    x = np.asarray(samples, dtype=np.float32)
    if orig_sr > target_sr * 1.25:
        # Lightweight box/Hann anti-alias pre-filter before decimation (no scipy dep).
        ratio = orig_sr / float(target_sr)
        taps = max(3, int(math.ceil(ratio * 2.0)) | 1)
        kernel = np.hanning(taps + 2)[1:-1].astype(np.float32)
        kernel /= max(float(kernel.sum()), 1e-8)
        x = np.convolve(x, kernel, mode="same")
    out_len = max(1, int(round(x.shape[0] * (target_sr / float(orig_sr)))))
    src_idx = np.linspace(0.0, max(0, x.shape[0] - 1), num=out_len, dtype=np.float64)
    y = np.interp(src_idx, np.arange(x.shape[0], dtype=np.float64), x.astype(np.float64))
    return np.ascontiguousarray(y, dtype=np.float32)


def _decode_pcm_wav_bytes(data: bytes, max_seconds: float = DEFAULT_MAX_SECONDS) -> tuple[np.ndarray, int, int] | None:
    if len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return None
    try:
        with wave.open(io.BytesIO(data), "rb") as wf:
            if wf.getcomptype() != "NONE":
                return None
            ch = int(wf.getnchannels())
            sw = int(wf.getsampwidth())
            sr = int(wf.getframerate())
            n_frames = int(wf.getnframes())
            if not 0 < ch <= 32 or not 1000 <= sr <= 384000 or sw not in (1, 2, 3, 4):
                return None
            n_frames = min(n_frames, int(math.ceil(sr * max_seconds)))
            raw = wf.readframes(n_frames)
    except (wave.Error, EOFError, ValueError):
        return None
    if len(raw) != n_frames * ch * sw:
        raise ValueError("Truncated PCM waveform")

    if not raw:
        return np.zeros((0,), dtype=np.float32), sr, ch
    if sw == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sw == 2:
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 3:
        b = np.frombuffer(raw, dtype=np.uint8)
        usable = (b.size // 3) * 3
        b = b[:usable].reshape(-1, 3)
        val = (
            b[:, 0].astype(np.int32)
            | (b[:, 1].astype(np.int32) << 8)
            | (b[:, 2].astype(np.int32) << 16)
        )
        val = np.where(val >= 0x800000, val - 0x1000000, val)
        arr = val.astype(np.float32) / 8388608.0
    else:
        arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0

    usable_samples = (arr.size // ch) * ch
    if usable_samples == 0:
        return np.zeros((0,), dtype=np.float32), sr, ch
    arr = arr[:usable_samples].reshape(-1, ch)
    mono = arr.mean(axis=1, dtype=np.float32)
    return np.ascontiguousarray(mono, dtype=np.float32), sr, ch


def _decode_via_ffmpeg(
    source: bytes | str,
    *,
    target_sr: int,
    max_seconds: float,
) -> np.ndarray:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required to decode non-PCM audio formats")
    cmd = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-protocol_whitelist",
        "file,pipe",
        "-i",
        "pipe:0" if isinstance(source, bytes) else source,
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(int(target_sr)),
        "-t",
        f"{float(max_seconds):.3f}",
        "-f",
        "f32le",
        "pipe:1",
    ]
    proc = subprocess.run(
        cmd,
        input=source if isinstance(source, bytes) else None,
        capture_output=True,
        check=False,
        timeout=30.0,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise ValueError(f"ffmpeg decode failed ({proc.returncode}): {err}")
    if not proc.stdout:
        return np.zeros((0,), dtype=np.float32)
    n_floats = len(proc.stdout) // 4
    arr = np.frombuffer(proc.stdout[: n_floats * 4], dtype="<f4").copy()
    arr = np.nan_to_num(arr, nan=0.0, posinf=4.0, neginf=-4.0)
    return np.ascontiguousarray(arr, dtype=np.float32)


def decode_audio_pcm(
    audio: bytes | bytearray | memoryview | str | os.PathLike | np.ndarray,
    *,
    target_sr: int = DEFAULT_SAMPLE_RATE,
    max_seconds: float = DEFAULT_MAX_SECONDS,
    clamp: bool = True,
    orig_sr: int | None = None,
) -> DecodedAudio:
    """Decode bytes, path, or NumPy waveform to mono float32 at `target_sr`."""
    max_samples = max(1, int(round(max_seconds * target_sr)))

    if isinstance(audio, np.ndarray):
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim == 2:
            if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
                orig_ch = int(arr.shape[0])
                mono = arr.mean(axis=0, dtype=np.float32)
            else:
                orig_ch = int(arr.shape[1])
                mono = arr.mean(axis=1, dtype=np.float32)
        elif arr.ndim == 1:
            orig_ch = 1
            mono = arr
        else:
            raise ValueError(f"Unsupported audio ndarray shape: {arr.shape}")
        src_sr = int(orig_sr or target_sr)
        mono = np.nan_to_num(mono, nan=0.0, posinf=4.0, neginf=-4.0)
        mono = _resample_linear(mono, src_sr, target_sr)
        if mono.shape[0] > max_samples:
            mono = mono[:max_samples]
        mono = np.clip(mono, -1.0, 1.0) if clamp else np.clip(mono, -4.0, 4.0)
        return DecodedAudio(
            samples=np.ascontiguousarray(mono, dtype=np.float32),
            sample_rate=target_sr,
            duration_s=float(mono.shape[0]) / float(target_sr),
            orig_sample_rate=src_sr,
            orig_channels=orig_ch,
        )

    if isinstance(audio, (bytes, bytearray, memoryview)):
        raw = bytes(audio)
        wav = _decode_pcm_wav_bytes(raw, max_seconds)
        if wav is not None:
            mono, src_sr, orig_ch = wav
            mono = _resample_linear(mono, src_sr, target_sr)
        else:
            mono = _decode_via_ffmpeg(raw, target_sr=target_sr, max_seconds=max_seconds)
            src_sr = target_sr
            orig_ch = 1
        if mono.shape[0] > max_samples:
            mono = mono[:max_samples]
        mono = np.clip(mono, -1.0, 1.0) if clamp else np.clip(mono, -4.0, 4.0)
        return DecodedAudio(
            samples=np.ascontiguousarray(mono, dtype=np.float32),
            sample_rate=target_sr,
            duration_s=float(mono.shape[0]) / float(target_sr),
            orig_sample_rate=src_sr,
            orig_channels=orig_ch,
        )

    if isinstance(audio, (str, os.PathLike)):
        path = os.fspath(audio)
        if path.lower().endswith(".wav"):
            with open(path, "rb") as f:
                raw = f.read()
            wav = _decode_pcm_wav_bytes(raw, max_seconds)
            if wav is not None:
                mono, src_sr, orig_ch = wav
                mono = _resample_linear(mono, src_sr, target_sr)
                if mono.shape[0] > max_samples:
                    mono = mono[:max_samples]
                mono = np.clip(mono, -1.0, 1.0) if clamp else np.clip(mono, -4.0, 4.0)
                return DecodedAudio(
                    samples=np.ascontiguousarray(mono, dtype=np.float32),
                    sample_rate=target_sr,
                    duration_s=float(mono.shape[0]) / float(target_sr),
                    orig_sample_rate=src_sr,
                    orig_channels=orig_ch,
                )
        mono = _decode_via_ffmpeg(path, target_sr=target_sr, max_seconds=max_seconds)
        if mono.shape[0] > max_samples:
            mono = mono[:max_samples]
        mono = np.clip(mono, -1.0, 1.0) if clamp else np.clip(mono, -4.0, 4.0)
        return DecodedAudio(
            samples=np.ascontiguousarray(mono, dtype=np.float32),
            sample_rate=target_sr,
            duration_s=float(mono.shape[0]) / float(target_sr),
            orig_sample_rate=target_sr,
            orig_channels=1,
        )

    raise TypeError(f"Unsupported audio input type: {type(audio)!r}")


def encode_wav_pcm16(samples: np.ndarray, sr: int = DEFAULT_SAMPLE_RATE) -> bytes:
    """Encode a 1D float32 waveform to mono 16-bit PCM WAV bytes."""
    x = np.asarray(samples, dtype=np.float32).reshape(-1)
    x = np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)
    pcm = np.rint(np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _to_dbfs(amp: float) -> float:
    return float(20.0 * math.log10(max(float(amp), 1e-5)))


def _clip01(v: float) -> float:
    return 0.0 if v <= 0.0 else (1.0 if v >= 1.0 else float(v))


def scan_audio_hazards(
    audio: bytes | bytearray | memoryview | str | os.PathLike | np.ndarray | DecodedAudio,
    *,
    sr: int = DEFAULT_SAMPLE_RATE,
) -> AudioHazardResult:
    """Run deterministic Layer-1 CPU audio hazard detection (`hazard/audio_jumpscare` + earrape pre-score)."""
    t0 = time.perf_counter()
    if isinstance(audio, DecodedAudio):
        decoded = audio
        sr = decoded.sample_rate
    else:
        decoded = decode_audio_pcm(audio, target_sr=sr, clamp=False, orig_sr=sr if isinstance(audio, np.ndarray) else None)
    x = decoded.samples
    n = int(x.shape[0])
    dur_s = decoded.duration_s

    if n == 0:
        return AudioHazardResult(
            hazards=(),
            jumpscare_detected=False,
            jumpscare_score=0.0,
            jumpscare_time_s=None,
            max_jump_db=0.0,
            dsp_earrape_score=0.0,
            earrape_detected=False,
            peak_dbfs=-100.0,
            rms_dbfs=-100.0,
            clip_fraction=0.0,
            worst_400ms_rms_dbfs=-100.0,
            worst_400ms_clip_fraction=0.0,
            worst_400ms_crest_db=0.0,
            duration_s=0.0,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    abs_x = np.abs(x)
    x_sq = x * x
    global_peak = float(abs_x.max())
    global_rms = float(math.sqrt(float(x_sq.mean())))
    global_clip = float((abs_x >= 0.98).mean())
    peak_dbfs = _to_dbfs(global_peak)
    rms_dbfs = _to_dbfs(global_rms)

    # Vectorized 50ms frame / 25ms hop envelope for jumpscare detection.
    frame_len = max(1, int(round(0.050 * sr)))
    hop_len = max(1, int(round(0.025 * sr)))
    jumpscare_score = 0.0
    jumpscare_detected = False
    jumpscare_time_s: float | None = None
    max_jump_db = 0.0

    if n >= frame_len:
        # Build non-copying sliding window view stepped by hop_len.
        n_frames = 1 + (n - frame_len) // hop_len
        stride = x.strides[0]
        frame_sq = np.lib.stride_tricks.as_strided(
            x_sq, shape=(n_frames, frame_len), strides=(stride * hop_len, stride)
        )
        frame_abs = np.lib.stride_tricks.as_strided(
            abs_x, shape=(n_frames, frame_len), strides=(stride * hop_len, stride)
        )
        frame_rms = np.sqrt(np.mean(frame_sq, axis=1))
        frame_peak = np.max(frame_abs, axis=1)
        frame_rms_db = 20.0 * np.log10(np.maximum(frame_rms, 1e-5))
        frame_peak_db = 20.0 * np.log10(np.maximum(frame_peak, 1e-5))

        min_onset = max(28, int(math.ceil(0.75 / 0.025)))
        best_score = 0.0
        best_qual_score = -1.0
        best_qual_time: float | None = None
        for i in range(min_onset, max(min_onset, n_frames - 10)):
            pre_start = max(0, i - 120)
            pre_end = max(0, i - 4)
            if pre_end - pre_start < 24:
                continue
            pre_p90_db = float(np.percentile(frame_rms_db[pre_start:pre_end], 90))
            post_end = min(n_frames, i + 16)
            post_p75_db = float(np.percentile(frame_rms_db[i:post_end], 75))
            post_peak_db = float(np.max(frame_peak_db[i:post_end]))
            jump_db = post_p75_db - pre_p90_db
            if jump_db > max_jump_db:
                max_jump_db = jump_db
            jump_gate = _clip01((jump_db - 16.0) / 8.0)
            quiet_gate = _clip01((-18.0 - pre_p90_db) / 4.0)
            loud_gate = _clip01((post_p75_db + 11.5) / 4.0)
            peak_gate = _clip01((post_peak_db + 5.5) / 4.0)
            score = jump_gate * quiet_gate * loud_gate * peak_gate
            if score > best_score:
                best_score = score
            qualifies = (
                pre_p90_db <= -22.0
                and post_p75_db >= -7.5
                and post_peak_db >= -1.5
                and jump_db >= 22.0
                and score >= JUMPSCARE_THRESHOLD
            )
            if qualifies and score > best_qual_score:
                best_qual_score = score
                best_qual_time = round(i * (hop_len / float(sr)), 3)

        jumpscare_score = best_score
        if best_qual_time is not None:
            jumpscare_detected = True
            jumpscare_score = best_qual_score
            jumpscare_time_s = best_qual_time

    # Sliding 400ms cumulative-sum metrics for earrape pre-scoring (raw + 24kbps Opus robust).
    win_len = min(n, max(1, int(round(0.400 * sr))))
    step_len = max(1, int(round(0.050 * sr)))
    clip_mask = (abs_x >= 0.98).astype(np.float64)
    rail_mask = (abs_x >= 0.90).astype(np.float64)
    cs_sq = np.empty(n + 1, dtype=np.float64)
    cs_sq[0] = 0.0
    np.cumsum(x_sq.astype(np.float64), out=cs_sq[1:])
    cs_clip = np.empty(n + 1, dtype=np.float64)
    cs_clip[0] = 0.0
    np.cumsum(clip_mask, out=cs_clip[1:])
    cs_rail = np.empty(n + 1, dtype=np.float64)
    cs_rail[0] = 0.0
    np.cumsum(rail_mask, out=cs_rail[1:])

    starts = np.arange(0, max(1, n - win_len + 1), step_len, dtype=np.int64)
    ends = np.minimum(n, starts + win_len)
    counts = np.maximum(ends - starts, 1).astype(np.float64)
    win_rms = np.sqrt((cs_sq[ends] - cs_sq[starts]) / counts)
    win_rms_db = 20.0 * np.log10(np.maximum(win_rms, 1e-5))
    win_clip = (cs_clip[ends] - cs_clip[starts]) / counts
    win_rail = (cs_rail[ends] - cs_rail[starts]) / counts

    # Window peak computed via 50ms block maxima.
    n_blocks = max(1, (n + step_len - 1) // step_len)
    pad_n = n_blocks * step_len
    if pad_n > n:
        blk_abs = np.pad(abs_x, (0, pad_n - n), mode="constant")
    else:
        blk_abs = abs_x[:pad_n]
    block_peaks = blk_abs.reshape(n_blocks, step_len).max(axis=1)
    blocks_per_win = max(1, win_len // step_len)
    win_peaks = np.empty(starts.shape[0], dtype=np.float32)
    for idx, s in enumerate(starts):
        b0 = int(s // step_len)
        b1 = min(n_blocks, max(b0 + 1, b0 + blocks_per_win))
        win_peaks[idx] = float(block_peaks[b0:b1].max())
    win_peak_db = 20.0 * np.log10(np.maximum(win_peaks, 1e-5))
    win_crest_db = win_peak_db - win_rms_db

    clip_score = np.clip((win_clip - 0.02) / 0.06, 0.0, 1.0)
    rms_score = np.clip((win_rms_db + 6.5) / 2.3, 0.0, 1.0)
    crest_score = np.clip((5.5 - win_crest_db) / 1.2, 0.0, 1.0)
    rail_score = np.clip((win_rail - 0.05) / 0.09, 0.0, 1.0)
    density_score = rms_score * crest_score * rail_score
    win_scores = np.maximum(clip_score, density_score)

    best_win = int(np.argmax(win_scores))
    dsp_earrape_score = float(win_scores[best_win])
    earrape_detected = bool(dsp_earrape_score >= EARRAPE_THRESHOLD)
    worst_400ms_rms_dbfs = float(win_rms_db[best_win])
    worst_400ms_clip_fraction = float(win_clip[best_win])
    worst_400ms_crest_db = float(win_crest_db[best_win])

    hazards = (JUMPSCARE_HAZARD_LABEL,) if jumpscare_detected else ()
    return AudioHazardResult(
        hazards=hazards,
        jumpscare_detected=jumpscare_detected,
        jumpscare_score=round(jumpscare_score, 6),
        jumpscare_time_s=jumpscare_time_s,
        max_jump_db=round(max_jump_db, 3),
        dsp_earrape_score=round(dsp_earrape_score, 6),
        earrape_detected=earrape_detected,
        peak_dbfs=round(peak_dbfs, 3),
        rms_dbfs=round(rms_dbfs, 3),
        clip_fraction=round(global_clip, 6),
        worst_400ms_rms_dbfs=round(worst_400ms_rms_dbfs, 3),
        worst_400ms_clip_fraction=round(worst_400ms_clip_fraction, 6),
        worst_400ms_crest_db=round(worst_400ms_crest_db, 3),
        duration_s=round(dur_s, 4),
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )
