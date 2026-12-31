"""P1_AudioSeamSmooth: MiniMax H3 链引擎音频接缝平滑节点。

解决链引擎在 cut(0) 硬切或跨场景拼接时（overlap=0 导致音频上下文清零）产生的：
- 室外/室内底噪响度突变（±6~12 dB）；
- 切镜瞬间低频引擎轰鸣（60~140 Hz）突然暴涨；
- 可选外挂一条连续 BGM / 氛围音轨（支持自动循环裁切与人声段轻微闪避）；
- 可选在指定切点叠加极克制的低频气浪过渡（默认 0.0 关闭，保持纯原声）。

零外部重依赖：仅使用 torch + numpy + 标准库，兼容任意 ComfyUI 环境。
"""

from __future__ import annotations

import logging
import math
import os
import shutil
import subprocess
import tempfile
import wave
from typing import Any, List, Optional, Tuple

import numpy as np
import torch

_LOG = logging.getLogger("P1_H3UpscaleBridge.AudioSeamSmooth")


def _smooth_step(t: np.ndarray, t_mid: float, width: float) -> np.ndarray:
    if width <= 1e-6:
        return (t >= t_mid).astype(np.float32)
    u = np.clip((t - (t_mid - width * 0.5)) / width, 0.0, 1.0)
    return (0.5 - 0.5 * np.cos(np.pi * u)).astype(np.float32)


def _one_pole_lowpass(x: np.ndarray, sr: int, cutoff_hz: float) -> np.ndarray:
    """Zero-phase-like fast FFT lowpass (pure numpy, no scipy dependency required)."""
    n = x.shape[0]
    if n < 8:
        return x.copy()
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    # Smooth 2nd-order Butterworth-like magnitude response
    ratio = freqs / max(1.0, float(cutoff_hz))
    h = 1.0 / (1.0 + ratio ** 4)
    spec = np.fft.rfft(x, axis=0)
    return np.fft.irfft(spec * h[:, None], n=n, axis=0).astype(np.float32)


def _bandpass_fft(x: np.ndarray, sr: int, f_lo: float, f_hi: float) -> np.ndarray:
    n = x.shape[0]
    if n < 8:
        return x.copy()
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    hp = 1.0 - 1.0 / (1.0 + (freqs / max(1.0, f_lo)) ** 4)
    lp = 1.0 / (1.0 + (freqs / max(1.0, f_hi)) ** 4)
    spec = np.fft.rfft(x, axis=0)
    return np.fft.irfft(spec * (hp * lp)[:, None], n=n, axis=0).astype(np.float32)


def extract_cut_times_from_state(state: Any, duration_sec: float) -> List[float]:
    """Extract cut(0) / scene-boundary timestamps (seconds) from H3 Chain Engine state/plan."""
    if not isinstance(state, dict):
        return []
    plan = state.get("plan") if isinstance(state.get("plan"), dict) else state
    fps = float(plan.get("fps") or state.get("fps") or 24.0)
    shots = (
        plan.get("shots")
        or plan.get("scenes")
        or plan.get("segments")
        or state.get("shots")
        or []
    )
    if not isinstance(shots, list) or len(shots) <= 1:
        return []

    cuts: List[float] = []
    running_sec = 0.0
    for idx, shot in enumerate(shots):
        if not isinstance(shot, dict):
            continue
        if idx > 0:
            # Identify cut(0) / non-overlapping scene transitions
            ov = shot.get("overlap_frames", shot.get("overlap", None))
            trans = str(shot.get("transition", shot.get("transition_mode", ""))).lower()
            is_cut = (ov == 0) or ("cut" in trans) or (ov is None and idx > 0)
            t_sec = None
            if "audio_start_seconds" in shot and shot["audio_start_seconds"] is not None:
                t_sec = float(shot["audio_start_seconds"])
            elif "generation_start_frame" in shot and shot["generation_start_frame"] is not None:
                t_sec = float(shot["generation_start_frame"]) / fps
            elif running_sec > 0.0:
                t_sec = running_sec

            if is_cut and t_sec is not None and 0.15 < t_sec < duration_sec - 0.15:
                cuts.append(round(t_sec, 4))

        # Advance running estimate if explicit timestamps are absent
        df = shot.get("delivered_frames") or shot.get("raw_frames") or shot.get("frames") or shot.get("length")
        if df is not None:
            running_sec += float(df) / fps
        elif "duration" in shot and shot["duration"] is not None:
            running_sec += float(shot["duration"])

    return sorted(set(cuts))


def parse_manual_times(cut_times_sec: str, duration_sec: float) -> List[float]:
    if not cut_times_sec or not cut_times_sec.strip():
        return []
    out: List[float] = []
    for part in cut_times_sec.replace("，", ",").replace(";", ",").split(","):
        p = part.strip()
        if not p:
            continue
        try:
            v = float(p)
            if 0.05 < v < duration_sec - 0.05:
                out.append(round(v, 4))
        except ValueError:
            continue
    return sorted(set(out))


def auto_detect_audio_seams(mono: np.ndarray, sr: int, min_gap_sec: float = 2.0) -> List[float]:
    """Detect sudden RMS loudness step jumps (>= 6.5 dB between adjacent 300ms windows)."""
    win = max(1, int(sr * 0.1))
    n_win = len(mono) // win
    if n_win < 10:
        return []
    frames = mono[: n_win * win].reshape(n_win, win)
    db = 20.0 * np.log10(np.sqrt(np.mean(frames ** 2, axis=1)) + 1e-10)
    cands: List[Tuple[float, float]] = []
    for i in range(3, n_win - 3):
        b = float(np.mean(db[i - 3 : i]))
        a = float(np.mean(db[i : i + 3]))
        jump = abs(a - b)
        if jump >= 6.5:
            cands.append((i * 0.1, jump))
    # Non-maximum suppression within min_gap_sec
    cands.sort(key=lambda x: -x[1])
    picked: List[float] = []
    for t_sec, _ in cands:
        if all(abs(t_sec - p) >= min_gap_sec for p in picked):
            picked.append(round(t_sec, 3))
    return sorted(picked)


def _make_subtle_whoosh(sr: int, pre: float = 0.20, post: float = 0.24, intensity: float = 0.30, seed: int = 22) -> np.ndarray:
    L = int((pre + post) * sr)
    p = int(pre * sr)
    tt = (np.arange(L, dtype=np.float32) - p) / sr
    rng = np.random.default_rng(seed)

    noise = rng.standard_normal((L, 2)).astype(np.float32)
    body = _bandpass_fft(noise, sr, 160.0, 750.0)
    air = _bandpass_fft(noise, sr, 650.0, 2000.0)
    body /= float(np.std(body)) + 1e-6
    air /= float(np.std(air)) + 1e-6

    env_b = np.where(tt < 0, np.exp(tt / 0.075), np.exp(-tt / 0.095)).astype(np.float32)
    env_a = np.where(tt < 0, np.exp(tt / 0.055), np.exp(-tt / 0.060)).astype(np.float32)
    edge = _smooth_step(tt, -pre + 0.02, 0.04) * (1.0 - _smooth_step(tt, post - 0.03, 0.06))
    env_b *= edge
    env_a *= edge

    pan = 0.5 + 0.20 * np.tanh(tt * 7.0)
    stereo_w = np.stack([np.sqrt(1.0 - pan), np.sqrt(pan)], axis=1).astype(np.float32)
    whoosh = (body * env_b[:, None] * 0.20 + air * env_a[:, None] * 0.065) * stereo_w

    sub = np.zeros((L, 2), dtype=np.float32)
    mask = tt >= -0.01
    ts = np.maximum(0.0, tt[mask] + 0.01)
    freq_t = 38.0 + 50.0 * np.exp(-ts / 0.085)
    phase = 2.0 * np.pi * np.cumsum(freq_t) / sr
    s_env = (1.0 - np.exp(-ts / 0.010)) * np.exp(-ts / 0.13)
    s_wave = (np.tanh(np.sin(phase) * 1.35) * s_env * 0.26).astype(np.float32)
    sub[mask, 0] = s_wave
    sub[mask, 1] = s_wave
    return (whoosh + sub) * float(intensity)


def smooth_audio_seams(
    waveform_tc: np.ndarray,
    sr: int,
    cut_times: List[float],
    seam_ms: int = 140,
    level_scenes: bool = True,
    sub_bass_smooth: float = 0.30,
    transition_sfx_gain: float = 0.0,
    bgm_tc: Optional[np.ndarray] = None,
    bgm_volume_db: float = -16.0,
) -> Tuple[np.ndarray, str]:
    """Core numpy audio seam smoothing pipeline (pure float32 [T, C], zero reversed splices)."""
    x = waveform_tc.astype(np.float32, copy=True)
    n, ch = x.shape
    dur = n / float(sr)
    t = np.arange(n, dtype=np.float32) / float(sr)

    y = x.copy()
    valid_cuts = sorted([c for c in cut_times if 0.05 < c < dur - 0.05])

    # 1. Smooth macro loudness alignment across cut segments (zero dialogue pumping)
    if level_scenes and valid_cuts:
        bounds = [0.0] + valid_cuts + [dur]
        seg_rms: List[float] = []
        for s0, s1 in zip(bounds[:-1], bounds[1:]):
            i0, i1 = int(s0 * sr), int(s1 * sr)
            seg = y[i0:i1]
            r = float(np.sqrt(np.mean(seg ** 2) + 1e-10)) if len(seg) > 0 else 0.1
            seg_rms.append(r)
        med_rms = float(np.median(seg_rms))
        seg_gains = [float(np.clip((med_rms / max(r, 1e-4)) ** 0.65, 0.65, 1.55)) for r in seg_rms]

        gain_curve = np.full(n, seg_gains[0], dtype=np.float32)
        ramp_w = max(0.30, min(0.85, seam_ms / 1000.0 * 4.0))
        for idx, ct in enumerate(valid_cuts):
            delta = seg_gains[idx + 1] - seg_gains[idx]
            gain_curve += delta * _smooth_step(t, ct, ramp_w)
        y *= gain_curve[:, None]

    # 2. Gentle low-frequency (<140 Hz) boom leveling across cuts
    if sub_bass_smooth > 0.01 and valid_cuts:
        sub = _one_pole_lowpass(y, sr, 140.0)
        bounds = [0.0] + valid_cuts + [dur]
        sub_rms = [
            float(np.sqrt(np.mean(sub[int(s0 * sr) : int(s1 * sr)] ** 2) + 1e-10))
            for s0, s1 in zip(bounds[:-1], bounds[1:])
        ]
        med_sub = float(np.median(sub_rms))
        sub_att = np.zeros(n, dtype=np.float32)
        for idx, (s0, s1) in enumerate(zip(bounds[:-1], bounds[1:])):
            if sub_rms[idx] > med_sub * 1.15:
                excess = min(0.75, (1.0 - med_sub / sub_rms[idx]) * float(sub_bass_smooth) * 1.6)
                mask = _smooth_step(t, s0, 0.40) - _smooth_step(t, s1, 0.40)
                sub_att += excess * mask
        y = y - sub * np.clip(sub_att, 0.0, 0.65)[:, None]

    # 3. Gentle micro-pocket feather right at each cut (eliminates hard click/step without reversed stutter)
    if seam_ms > 0 and valid_cuts:
        sigma = max(0.025, (seam_ms / 1000.0) * 0.5)
        dip_depth = 0.28 if transition_sfx_gain > 0.05 else 0.18
        for ct in valid_cuts:
            dip = 1.0 - dip_depth * np.exp(-0.5 * ((t - ct) / sigma) ** 2)
            y *= dip[:, None]

    # 4. Optional subtle cinema whoosh transition bridge (default 0.0 = off)
    if transition_sfx_gain > 0.01 and valid_cuts:
        sfx = np.zeros_like(y)
        for idx, ct in enumerate(valid_cuts):
            wh = _make_subtle_whoosh(sr, pre=0.20, post=0.24, intensity=float(transition_sfx_gain), seed=20 + idx)
            if ch == 1:
                wh = wh.mean(axis=1, keepdims=True)
            elif ch > 2:
                wh = np.tile(wh[:, :1], (1, ch))
            c = int(ct * sr)
            s0 = c - int(0.20 * sr)
            s1 = s0 + len(wh)
            dst0, dst1 = max(0, s0), min(n, s1)
            src0, src1 = dst0 - s0, dst1 - s0
            if dst1 > dst0:
                sfx[dst0:dst1] += wh[src0:src1]
        y = y + sfx

    # 5. Optional continuous BGM / room-tone glue track (auto-loop/trim + gentle dialogue ducking)
    bgm_note = "none"
    if bgm_tc is not None and bgm_tc.shape[0] > 0:
        b = bgm_tc.astype(np.float32)
        if b.shape[1] != ch:
            b = np.tile(b.mean(axis=1, keepdims=True), (1, ch))
        if b.shape[0] < n:
            reps = math.ceil(n / b.shape[0])
            b = np.tile(b, (reps, 1))[:n]
        else:
            b = b[:n]
        # Auto-duck BGM smoothly by up to -4.5 dB when main audio is loud (e.g. dialogue)
        win = max(1, int(sr * 0.35))
        cs = np.concatenate([[0.0], np.cumsum(np.mean(y ** 2, axis=1))])
        i0 = np.clip(np.arange(n) - win // 2, 0, n)
        i1 = np.clip(np.arange(n) + win // 2, 0, n)
        env = np.sqrt((cs[i1] - cs[i0]) / np.maximum(1, i1 - i0) + 1e-10)
        duck = np.clip(1.0 - 0.42 * np.clip((env - 0.12) / 0.18, 0.0, 1.0), 0.58, 1.0)
        bgm_lin = float(10.0 ** (bgm_volume_db / 20.0))
        y = y + b * (bgm_lin * duck)[:, None]
        bgm_note = f"mixed({bgm_volume_db:.1f}dB)"

    # 6. Transparent peak protection (never clip above -0.5 dBFS)
    peak = float(np.max(np.abs(y))) if n > 0 else 0.0
    if peak > 0.94:
        y = (np.tanh(y / peak * 1.08) * 0.94).astype(np.float32)

    info = (
        f"P1_AudioSeamSmooth: cuts={len(valid_cuts)} ({[round(c, 2) for c in valid_cuts]}), "
        f"seam_ms={seam_ms}, level={level_scenes}, sub={sub_bass_smooth:.2f}, "
        f"sfx={transition_sfx_gain:.2f}, bgm={bgm_note}, peak={float(np.max(np.abs(y))):.3f}"
    )
    return y, info


class P1_AudioSeamSmooth:
    """ComfyUI node: smooth cut(0) audio seams for MiniMax H3 Chain Engine."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
                "mode": (["auto_from_state", "manual_times", "auto_detect", "off"], {"default": "auto_from_state"}),
                "seam_ms": ("INT", {"default": 140, "min": 0, "max": 600, "step": 10}),
                "level_scenes": ("BOOLEAN", {"default": True}),
                "sub_bass_smooth": ("FLOAT", {"default": 0.30, "min": 0.0, "max": 0.80, "step": 0.05}),
                "transition_sfx_gain": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05}),
            },
            "optional": {
                "state": ("*",),
                "cut_times_sec": ("STRING", {"default": "", "multiline": False}),
                "bgm_audio": ("AUDIO",),
                "bgm_volume_db": ("FLOAT", {"default": -16.0, "min": -40.0, "max": 0.0, "step": 1.0}),
            },
        }

    RETURN_TYPES = ("AUDIO", "STRING", "STRING")
    RETURN_NAMES = ("audio", "seam_times", "info")
    FUNCTION = "process"
    CATEGORY = "P1_H3UpscaleBridge"

    def process(
        self,
        audio: dict,
        mode: str = "auto_from_state",
        seam_ms: int = 140,
        level_scenes: bool = True,
        sub_bass_smooth: float = 0.30,
        transition_sfx_gain: float = 0.0,
        state: Any = None,
        cut_times_sec: str = "",
        bgm_audio: Optional[dict] = None,
        bgm_volume_db: float = -16.0,
    ):
        wf: torch.Tensor = audio["waveform"]
        sr: int = int(audio["sample_rate"])

        if mode == "off" or wf.numel() == 0:
            return (audio, "", "P1_AudioSeamSmooth: bypass (off)")

        # Expect [B, C, T]
        orig_device = wf.device
        orig_dtype = wf.dtype
        wf_np = wf.detach().cpu().float().numpy()
        if wf_np.ndim == 2:
            wf_np = wf_np[None, :, :]

        bgm_np = None
        if isinstance(bgm_audio, dict) and "waveform" in bgm_audio:
            bw = bgm_audio["waveform"].detach().cpu().float().numpy()
            if bw.ndim == 2:
                bw = bw[None, :, :]
            bgm_np = bw[0].T  # [T, C]
            bsr = int(bgm_audio.get("sample_rate", sr))
            if bsr != sr and bgm_np.shape[0] > 1:
                # Simple linear resample to match main audio sample_rate
                new_len = max(1, int(round(bgm_np.shape[0] * sr / bsr)))
                old_idx = np.linspace(0, bgm_np.shape[0] - 1, new_len, dtype=np.float32)
                bgm_np = np.stack(
                    [np.interp(old_idx, np.arange(bgm_np.shape[0]), bgm_np[:, c]) for c in range(bgm_np.shape[1])],
                    axis=1,
                ).astype(np.float32)

        out_batches = []
        last_cuts: List[float] = []
        last_info = ""
        for b_idx in range(wf_np.shape[0]):
            tc = wf_np[b_idx].T  # [T, C]
            dur = tc.shape[0] / float(sr)
            if mode == "auto_from_state":
                cuts = extract_cut_times_from_state(state, dur)
                if not cuts and cut_times_sec.strip():
                    cuts = parse_manual_times(cut_times_sec, dur)
            elif mode == "manual_times":
                cuts = parse_manual_times(cut_times_sec, dur)
            else:
                cuts = auto_detect_audio_seams(tc.mean(axis=1), sr)

            y_tc, info = smooth_audio_seams(
                tc,
                sr=sr,
                cut_times=cuts,
                seam_ms=seam_ms,
                level_scenes=level_scenes,
                sub_bass_smooth=sub_bass_smooth,
                transition_sfx_gain=transition_sfx_gain,
                bgm_tc=bgm_np,
                bgm_volume_db=bgm_volume_db,
            )
            out_batches.append(y_tc.T)  # [C, T]
            last_cuts = cuts
            last_info = info

        out_arr = np.stack(out_batches, axis=0)
        out_tensor = torch.from_numpy(out_arr).to(device=orig_device, dtype=orig_dtype)
        seams_str = ", ".join(f"{c:.3f}" for c in last_cuts)
        _LOG.info(last_info)
        return ({"waveform": out_tensor, "sample_rate": sr}, seams_str, last_info)


class P1_VideoAudioSeamSmooth:
    """ComfyUI node: plug directly after #216 MiniMaxH3ChainAssemble.video_path.

    Reads the assembled MP4's audio stream via ffmpeg, applies cut(0) audio seam smoothing
    (macro loudness leveling + <140Hz sub-bass smoothing + optional BGM/whoosh), and
    losslessly remuxes (-c:v copy) with zero video quality loss.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video_path": ("STRING", {"forceInput": True}),
                "mode": (["auto_from_state", "manual_times", "auto_detect", "off"], {"default": "auto_from_state"}),
                "seam_ms": ("INT", {"default": 140, "min": 0, "max": 600, "step": 10}),
                "level_scenes": ("BOOLEAN", {"default": True}),
                "sub_bass_smooth": ("FLOAT", {"default": 0.30, "min": 0.0, "max": 0.80, "step": 0.05}),
                "transition_sfx_gain": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "overwrite_input": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "state": ("*",),
                "cut_times_sec": ("STRING", {"default": "", "multiline": False}),
                "bgm_audio": ("AUDIO",),
                "bgm_volume_db": ("FLOAT", {"default": -16.0, "min": -40.0, "max": 0.0, "step": 1.0}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("video_path", "seam_times", "info")
    FUNCTION = "process"
    CATEGORY = "P1_H3UpscaleBridge"

    @staticmethod
    def _find_ffmpeg() -> str:
        ff = shutil.which("ffmpeg")
        if ff:
            return ff
        try:
            import imageio_ffmpeg
            return imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            return "ffmpeg"

    def process(
        self,
        video_path: str,
        mode: str = "auto_from_state",
        seam_ms: int = 140,
        level_scenes: bool = True,
        sub_bass_smooth: float = 0.30,
        transition_sfx_gain: float = 0.0,
        overwrite_input: bool = True,
        state: Any = None,
        cut_times_sec: str = "",
        bgm_audio: Optional[dict] = None,
        bgm_volume_db: float = -16.0,
    ):
        vp = (video_path or "").strip()
        if mode == "off" or not vp or not os.path.isfile(vp):
            return (vp, "", f"P1_VideoAudioSeamSmooth: bypass (mode={mode}, exists={os.path.isfile(vp) if vp else False})")

        ffmpeg = self._find_ffmpeg()
        with tempfile.TemporaryDirectory(prefix="p1_audio_seam_") as tmp:
            in_wav = os.path.join(tmp, "in.wav")
            out_wav = os.path.join(tmp, "out.wav")
            out_mp4 = os.path.join(tmp, "out.mp4")

            r1 = subprocess.run(
                [ffmpeg, "-y", "-i", vp, "-vn", "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", in_wav],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            if r1.returncode != 0 or not os.path.isfile(in_wav) or os.path.getsize(in_wav) < 128:
                return (vp, "", "P1_VideoAudioSeamSmooth: skipped (no audio stream in video)")

            with wave.open(in_wav, "rb") as w:
                sr = w.getframerate()
                ch = w.getnchannels()
                raw = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
            tc = raw.reshape(-1, ch).astype(np.float32) / 32768.0
            dur = tc.shape[0] / float(sr)

            if mode == "auto_from_state":
                cuts = extract_cut_times_from_state(state, dur)
                if not cuts and cut_times_sec.strip():
                    cuts = parse_manual_times(cut_times_sec, dur)
            elif mode == "manual_times":
                cuts = parse_manual_times(cut_times_sec, dur)
            else:
                cuts = auto_detect_audio_seams(tc.mean(axis=1), sr)

            bgm_np = None
            if isinstance(bgm_audio, dict) and "waveform" in bgm_audio:
                bw = bgm_audio["waveform"].detach().cpu().float().numpy()
                if bw.ndim == 2:
                    bw = bw[None, :, :]
                bgm_np = bw[0].T
                bsr = int(bgm_audio.get("sample_rate", sr))
                if bsr != sr and bgm_np.shape[0] > 1:
                    new_len = max(1, int(round(bgm_np.shape[0] * sr / bsr)))
                    old_idx = np.linspace(0, bgm_np.shape[0] - 1, new_len, dtype=np.float32)
                    bgm_np = np.stack(
                        [np.interp(old_idx, np.arange(bgm_np.shape[0]), bgm_np[:, c]) for c in range(bgm_np.shape[1])],
                        axis=1,
                    ).astype(np.float32)

            y_tc, info = smooth_audio_seams(
                tc,
                sr=sr,
                cut_times=cuts,
                seam_ms=seam_ms,
                level_scenes=level_scenes,
                sub_bass_smooth=sub_bass_smooth,
                transition_sfx_gain=transition_sfx_gain,
                bgm_tc=bgm_np,
                bgm_volume_db=bgm_volume_db,
            )

            out_i16 = np.clip(y_tc * 32767.0, -32768, 32767).astype(np.int16)
            with wave.open(out_wav, "wb") as wo:
                wo.setnchannels(ch)
                wo.setsampwidth(2)
                wo.setframerate(sr)
                wo.writeframes(out_i16.tobytes())

            r2 = subprocess.run(
                [
                    ffmpeg, "-y", "-i", vp, "-i", out_wav,
                    "-map", "0:v:0", "-map", "1:a:0",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", str(sr),
                    "-movflags", "+faststart", out_mp4,
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            if r2.returncode != 0 or not os.path.isfile(out_mp4):
                return (vp, "", f"P1_VideoAudioSeamSmooth: ffmpeg remux failed ({r2.returncode})")

            if overwrite_input:
                final_path = vp
            else:
                stem, ext = os.path.splitext(vp)
                final_path = f"{stem}_audio_smooth{ext or '.mp4'}"
            shutil.copy2(out_mp4, final_path)

        seams_str = ", ".join(f"{c:.3f}" for c in cuts)
        _LOG.info(info)
        return (final_path, seams_str, info)


NODE_CLASS_MAPPINGS = {
    "P1_AudioSeamSmooth": P1_AudioSeamSmooth,
    "P1_VideoAudioSeamSmooth": P1_VideoAudioSeamSmooth,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "P1_AudioSeamSmooth": "P1 音频接缝平滑（AUDIO 流）",
    "P1_VideoAudioSeamSmooth": "P1 成片音频接缝平滑（接 #216 之后）",
}
