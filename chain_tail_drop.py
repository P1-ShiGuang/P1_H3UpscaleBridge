"""P1_ChainTailDrop: 链引擎回流前的“真·砍尾 17 帧”外部节点（零侵入第三方插件）。

作用位置：在 sampler/解码输出进入 H3 链引擎子图 [1799] 之前（外部 4 根回流线：
images / audio / sampled_latent / images_1），按需把“本段生成的最后 N 帧”从四路流里
一起砍掉，并把 state["plan"] 里本段的 raw_frames / delivered_frames /
total_delivered_frames（以及后续段的 generation_start_frame）同步减掉 N，
让 Contex-Loop 的 LoopTrim / SegmentSave / LoopEnd / Assemble 的帧数账严丝合缝。

为什么必须四路一起砍 + 改 plan（只读源码核实，见 README 实测记录）：
- SegmentSave: 硬校验 images.shape[0] == shot["delivered_frames"]；
- LoopTrim: 以 images 帧数匹配音频（match_tail 会 conform 到 frames/fps*sr）；
- 续接：LoopEnd 把本段 delivered 的尾部 frames 作为下一段 previous_frames，
  masked_av 还用 previous_latent（video latent T / audio latent T 必须与新帧数一致）；
- Assemble: 用 manifest 的 delivered_frames 合计与 clip 文件对账。

H3 的真实压缩比（实测 checkpoint 张量核实，90 帧 → video [1,24,27,36,64] / audio [1,32,2,150]）：
- video latent: pixel_frames(T) = Σ FRAME_PER_TOKEN[k%5]（(1,4,4,4,4)）→ 17 像素帧 = 5 个 latent 步；
- audio latent: 40 Hz → T_audio = round(frames/24*40)；17 帧 = 90→73 时 150→122；
- 音频 PCM: 32 kHz（H3 音频 VAE 输出）→ 精确采样点 = round(frames/24*sample_rate)。
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import torch

_LOG = logging.getLogger("P1_H3UpscaleBridge.ChainTailDrop")

FPS = 24
AUDIO_HZ = 40
FRAME_PER_TOKEN = (1, 4, 4, 4, 4)

MODES = ["auto_before_continuation", "all_except_last", "always", "off"]
DEFAULT_TAIL_DROP = 17
MAX_TAIL_DROP = 68

# 下一段“需要续接”的 continuation_mode：任何 masked/AV 续接模式，或带 context 的 guide 家族
MASKED_CONTINUATION_MODES = {"masked_av", "tapered_av", "feathered_av", "audio_feathered_av",
                             "drift_control_av", "color_stable_drift_av"}
GUIDE_CONTINUATION_MODES = {"guide", "tone_carry_guide", "latent_guide", "tapered_guide"}


# --------------------------------------------------------------------------- #
# H3 帧数/步数换算（与 ComfyUI comfy_extras/nodes_minimax_h3.py 的公式一致）
# --------------------------------------------------------------------------- #
def video_latent_t(frames: int) -> int:
    frames = int(frames)
    return 2 if frames <= 5 else ((frames - 5) // 17) * 5 + 2


def pixel_frames_from_latent_t(latent_t: int) -> int:
    return sum(FRAME_PER_TOKEN[k % 5] for k in range(int(latent_t)))


def audio_latent_t(frames: int) -> int:
    return int(round(int(frames) / float(FPS) * AUDIO_HZ))


def audio_samples(frames: int, sample_rate: int) -> int:
    return int(round(int(frames) / float(FPS) * int(sample_rate)))


# --------------------------------------------------------------------------- #
# 纯函数：模式判定 / plan 账本 / 四路裁切（可单测）
# --------------------------------------------------------------------------- #
def resolve_drop_frames(mode: str, tail_drop_frames: int, index: int, end_clip: int,
                        plan: Optional[dict], shot: Optional[dict], raw_frames: int) -> int:
    """返回本段应该砍掉的尾帧数（0=不砍）。"""
    drop = max(0, min(int(tail_drop_frames or 0), MAX_TAIL_DROP))
    mode = str(mode or "auto_before_continuation")
    if mode == "off" or drop == 0 or not shot:
        return 0
    if mode == "always":
        want = True
    elif mode == "all_except_last":
        want = int(index) < int(end_clip)
    elif mode == "auto_before_continuation":
        want = int(index) < int(end_clip) and next_shot_needs_context(plan or {}, int(index))
    else:
        raise ValueError(f"P1_ChainTailDrop: 未知 mode={mode!r}，可选 {MODES}")
    if not want:
        return 0
    # 至少要留 1 帧；raw & drop 都满足 17k+5，减 17 的倍数后仍落在 H3 网格上
    return min(drop, max(0, int(raw_frames) - 1))


def next_shot_needs_context(plan: dict, index: int) -> bool:
    shots = plan.get("shots") or []
    if index < 0 or index >= len(shots):
        return False
    compat = plan.get("compatibility") or {}
    nxt = shots[index]  # 0-based -> 下一段
    mode = str(nxt.get("continuation_mode") or compat.get("continuation_mode") or "guide")
    ctx = nxt.get("context_length")
    if ctx is None:
        ctx = compat.get("context_length", 0)
    ctx = int(ctx or 0)
    if mode in MASKED_CONTINUATION_MODES:
        return True
    if mode in GUIDE_CONTINUATION_MODES and ctx > 0:
        return True
    return False


def mutate_plan_for_drop(plan: dict, index: int, drop: int) -> dict:
    """把本段（1-based index）砍掉的 drop 帧同步进 plan 的帧数账，返回改动摘要。"""
    summary = {"raw_frames": None, "delivered_frames": None, "total_delivered_frames": None,
               "shifted_followers": 0}
    shots = plan.get("shots") or []
    if drop <= 0 or not (1 <= index <= len(shots)):
        return summary
    shot = shots[index - 1]
    old_raw = int(shot.get("raw_frames", 0))
    old_del = int(shot.get("delivered_frames", old_raw))
    shot["raw_frames"] = max(1, old_raw - drop)
    shot["delivered_frames"] = max(1, old_del - drop)
    shot["audio_duration_seconds"] = shot["raw_frames"] / float(FPS)
    summary["raw_frames"] = (old_raw, shot["raw_frames"])
    summary["delivered_frames"] = (old_del, shot["delivered_frames"])
    if "total_delivered_frames" in plan:
        old_total = int(plan["total_delivered_frames"])
        plan["total_delivered_frames"] = max(1, old_total - drop)
        summary["total_delivered_frames"] = (old_total, plan["total_delivered_frames"])
    for follower in shots[index:]:
        if "generation_start_frame" in follower:
            follower["generation_start_frame"] = int(follower["generation_start_frame"]) - drop
        if "audio_start_seconds" in follower and "generation_start_frame" in follower:
            follower["audio_start_seconds"] = max(0, int(follower["generation_start_frame"])) / float(FPS)
        summary["shifted_followers"] += 1
    return summary


def _unpack_latent(latent: dict):
    samples = latent["samples"]
    if hasattr(samples, "unbind"):
        parts = list(samples.unbind())
    elif isinstance(samples, (tuple, list)):
        parts = list(samples)
    else:
        raise ValueError(f"P1_ChainTailDrop: 不是 H3 AV latent（samples={type(samples).__name__}）")
    if len(parts) < 2:
        raise ValueError("P1_ChainTailDrop: H3 AV latent 缺少 audio 流")
    return parts[0], parts[1]


def cut_latent(latent: dict, new_frames: int) -> tuple[dict, dict]:
    """把 sampled_latent 的视频/音频 latent 一起裁到 new_frames 帧对应的时间步。"""
    video, audio = _unpack_latent(latent)
    v = video.unsqueeze(0) if video.ndim == 4 else video
    a = audio.unsqueeze(0) if audio.ndim == 3 else audio
    vt = video_latent_t(new_frames)
    at = audio_latent_t(new_frames)
    t_v_old, t_a_old = int(v.shape[2]), int(a.shape[-1])
    v2 = v[:, :, :min(vt, t_v_old)]
    a2 = a[..., :min(at, t_a_old)]
    if video.ndim == 4:
        v2 = v2.squeeze(0)
    if audio.ndim == 3:
        a2 = a2.squeeze(0)
    samples = latent["samples"]
    if hasattr(samples, "unbind"):
        new_samples = type(samples)([v2, a2])
    else:
        new_samples = [v2, a2]
    out = dict(latent)
    out["samples"] = new_samples
    info = {"video_t": (t_v_old, int(v2.shape[2]) if video.ndim == 5 else int(v2.shape[1])),
            "audio_t": (t_a_old, int(a2.shape[-1])), "expected": (vt, at)}
    return out, info


def cut_audio(audio: dict, new_frames: int) -> tuple[dict, tuple[int, int]]:
    sr = int(audio["sample_rate"])
    wf = audio["waveform"]
    keep = audio_samples(new_frames, sr)
    old = int(wf.shape[-1])
    keep = min(keep, old)
    out = dict(audio)
    out["waveform"] = wf[..., :keep]
    return out, (old, keep)


def plan_drop_for_upscaled(drop: int, raw_frames: int, up_frames: int) -> int:
    """防双重砍尾：判断 upscaled_images 还要不要再砍（返回 0 或应砍帧数）。

    1681 若已经按 geiru_drop_last 砍过（up_frames == raw - drop），就不再砍；
    若 up_frames == raw（0.8.0 常见，超分输出保持 raw 帧数），照砍 drop；
    其它情况按实际帧数差对齐到 raw - drop。
    """
    target = int(raw_frames) - int(drop)
    if drop <= 0:
        return 0
    if up_frames == raw_frames:
        return int(drop)
    if up_frames == target:
        return 0  # 1681 已经提前砍过，防双重
    if up_frames > target:
        return up_frames - target
    return 0  # 比目标还短：不动，交给引擎报错/告警


# --------------------------------------------------------------------------- #
# ComfyUI 节点
# --------------------------------------------------------------------------- #
class P1_ChainTailDrop:
    """链引擎回流前砍尾 N 帧（同时改 plan 的 raw/delivered 帧数账，四路流同步）。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "state": ("H3_CHAIN_STATE", {
                    "tooltip": "接 [1799] H3链引擎核心循环 的 state 输出（同一条 plan 对象，改动对内部 LoopTrim/SegmentSave/LoopEnd 立即可见）。",
                }),
                "sampled_latent": ("LATENT", {
                    "tooltip": "接 [1677] SamplerCustomAdvanced 输出（H3 AV latent）。",
                }),
                "images": ("IMAGE", {
                    "tooltip": "接 [219] VAEDecode 输出（RAW 解码帧）。",
                }),
                "audio": ("AUDIO", {
                    "tooltip": "接 [220] VAEDecodeAudio 输出（RAW 音频）。",
                }),
                "tail_drop_frames": ("INT", {
                    "default": DEFAULT_TAIL_DROP, "min": 0, "max": MAX_TAIL_DROP, "step": 1,
                    "tooltip": "砍掉尾部多少帧（默认 17；17=H3 尾段质量最差的 1 组 token）。",
                }),
                "mode": (MODES, {
                    "default": "auto_before_continuation",
                    "tooltip": "auto_before_continuation=仅当非末段且下一段需要续接（masked_av / audio_feathered_av / guide(ctx>0) 等）才砍；"
                               "all_except_last=除末段外都砍；always=每段都砍；off=不砍（原样透传）。",
                }),
            },
            "optional": {
                "upscaled_images": ("IMAGE", {
                    "tooltip": "接 [1696] GetVideoComponents.images（#1681 超分后的帧）。自动防双重砍尾：若 1681 已经比 raw 少 drop 帧则不再砍。",
                }),
            },
        }

    RETURN_TYPES = ("LATENT", "IMAGE", "AUDIO", "IMAGE", "INT", "STRING")
    RETURN_NAMES = ("sampled_latent", "images", "audio", "upscaled_images", "actual_drop", "info")
    OUTPUT_TOOLTIPS = (
        "裁尾后的 AV latent → 接 [1799].sampled_latent。",
        "裁尾后的解码帧 → 接 [1799].images。",
        "裁尾后的音频（精确 sample 边界）→ 接 [1799].audio。",
        "裁尾后的超分帧 → 接 [1799].images_1。",
        "本次实际砍掉的尾帧数（0=未砍）。",
        "四路输入/输出帧数、latent 步数与 plan 改动摘要。",
    )
    FUNCTION = "apply"
    CATEGORY = "conditioning/minimax/P1_Bridge"
    DESCRIPTION = (
        "真·砍尾 17 帧（零侵入链引擎）：在四路回流线进入 [1799] 之前，把本段最后 N 帧从 "
        "images / audio / sampled_latent(video+audio 时间步) / upscaled_images 同步裁掉，"
        "并把 state['plan'] 里本段 raw_frames / delivered_frames / total_delivered_frames "
        "与后续段 generation_start_frame 一起减 N；自动模式只在“非末段且下一段需要续接”时砍。"
    )

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("NaN")  # state/plan 每段都在变，禁止缓存

    def apply(self, state, sampled_latent, images, audio,
              tail_drop_frames=DEFAULT_TAIL_DROP, mode="auto_before_continuation",
              upscaled_images=None):
        img_n = int(images.shape[0])
        info: dict[str, Any] = {"index": None, "mode": str(mode), "drop": 0}

        plan = state.get("plan") if isinstance(state, dict) else None
        if not isinstance(plan, dict):
            text = f"P1_ChainTailDrop: state 里没有 plan，原样透传 ({img_n}f)"
            _LOG.info(text)
            return (sampled_latent, images, audio, upscaled_images, 0, text)

        shots = plan.get("shots") or []
        index = int(state.get("index") or 1)
        end_clip = int(state.get("end_clip") or len(shots) or 1)
        shot = shots[index - 1] if 1 <= index <= len(shots) else None
        raw_n = int(shot.get("raw_frames", img_n)) if shot else img_n
        # RAW 解码帧数应等于 plan.raw_frames；不一致时以实际帧数为准（并写进 info）
        actual_raw = img_n if img_n != raw_n else raw_n

        drop = resolve_drop_frames(mode, tail_drop_frames, index, end_clip, plan, shot, actual_raw)
        if drop <= 0:
            text = (f"P1_ChainTailDrop clip {index}/{end_clip} mode={mode}: 不砍 (raw={img_n}f) "
                    f"[{('末段' if index >= end_clip else '下一段不需要续接/开关关闭')}]")
            _LOG.info(text)
            return (sampled_latent, images, audio, upscaled_images, 0, text)

        new_n = actual_raw - drop

        # ---- 四路同步裁切 ----
        out_images = images[:new_n]
        out_audio, (a_old, a_new) = cut_audio(audio, new_n)
        out_latent, linfo = cut_latent(sampled_latent, new_n)

        out_up, up_note = None, "upscaled=None"
        if upscaled_images is not None:
            up_n = int(upscaled_images.shape[0])
            cut = plan_drop_for_upscaled(drop, actual_raw, up_n)
            if cut > 0:
                out_up = upscaled_images[:up_n - cut]
                up_note = f"upscaled {up_n}->{up_n - cut}" + (" (已按 raw-drop 对齐)" if cut != drop else "")
            else:
                out_up = upscaled_images
                up_note = (f"upscaled {up_n}f 不砍"
                           + (" (1681 已提前砍尾，防双重)" if up_n == actual_raw - drop else ""))

        # ---- plan 帧数账同步 ----
        ms = mutate_plan_for_drop(plan, index, drop)

        sr = int(audio.get("sample_rate", 0)) if isinstance(audio, dict) else 0
        text = (
            f"P1_ChainTailDrop clip {index}/{end_clip} mode={mode}: 砍尾 {drop}f -> {new_n}f | "
            f"images {img_n}->{int(out_images.shape[0])}f | "
            f"audio {a_old}->{a_new} samples @{sr}Hz ({(a_new / sr) if sr else 0:.4f}s) | "
            f"latent video T {linfo['video_t'][0]}->{linfo['video_t'][1]} (want {linfo['expected'][0]}), "
            f"audio T {linfo['audio_t'][0]}->{linfo['audio_t'][1]} (want {linfo['expected'][1]}) | "
            f"{up_note} | plan raw {ms['raw_frames']} delivered {ms['delivered_frames']} "
            f"total {ms['total_delivered_frames']} followers_shifted={ms['shifted_followers']}"
        )
        _LOG.info(text)
        print("[P1_ChainTailDrop] " + text, flush=True)
        return (out_latent, out_images, out_audio, out_up, drop, text)


NODE_CLASS_MAPPINGS = {
    "P1_ChainTailDrop": P1_ChainTailDrop,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "P1_ChainTailDrop": "P1 链引擎运输砍尾 (真·砍尾17帧/四路同步)",
}
