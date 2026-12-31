"""P1_ChainHeadDrop: 链引擎冷启动硬切段“砍头去首帧过渡”外部节点（零侵入第三方插件）。

作用位置：在 #1811 P1_ChainTailDrop 和 #1696 GetVideoComponents 之后、进入 #1799 H3 链引擎核心循环之前，
对冷启动/独立硬切段（clip_index == 1 或当前段 context_length == 0）自动裁掉开头 N 帧（默认 12 帧 = 0.50s）
的一采画面 images、1.5x 超分画面 upscaled_images 与音轨 audio（三路精确同步），并同步扣减 state['plan']
对应帧数账；绝不接收或裁切 sampled_latent，避免破坏潜空间时间维和 1.5x 超分。
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from .chain_tail_drop import mutate_plan_for_drop

_LOG = logging.getLogger("P1_H3UpscaleBridge.ChainHeadDrop")

MODES = ["auto_on_cold_start", "always", "off"]
DEFAULT_HEAD_DROP = 12
MAX_HEAD_DROP = 48
DEFAULT_FPS = 24.0


# --------------------------------------------------------------------------- #
# 纯函数：state 解析 / 裁切判定 / 音频砍头（可独立单测）
# --------------------------------------------------------------------------- #
def extract_state_context(state: Any) -> dict[str, Any]:
    """复用与 P1_ChainTailDrop 一致的 state 解析规则，提取 clip_index / context_length / next_context_length。"""
    if not isinstance(state, dict):
        return {
            "plan": None,
            "clip_index": 1,
            "context_length": 0,
            "next_context_length": 0,
            "shot": None,
        }

    plan = state.get("plan") if isinstance(state.get("plan"), dict) else None
    shots = (plan.get("shots") or []) if plan else []
    compat = (plan.get("compatibility") or {}) if plan else {}

    raw_idx = state.get("index")
    if raw_idx is None:
        raw_idx = state.get("clip_index")
    clip_index = int(raw_idx) if raw_idx is not None else 1

    shot = shots[clip_index - 1] if (1 <= clip_index <= len(shots)) else None

    if clip_index <= 1:
        ctx = 0
    elif shot is not None:
        raw_ctx = shot.get("context_length")
        if raw_ctx is None:
            raw_ctx = compat.get("context_length", 0)
        ctx = int(raw_ctx or 0)
    else:
        ctx = int(state.get("context_length") or 0)

    if plan is not None and 1 <= clip_index < len(shots):
        nxt = shots[clip_index]
        raw_nxt_ctx = nxt.get("context_length")
        if raw_nxt_ctx is None:
            raw_nxt_ctx = compat.get("context_length", 0)
        next_ctx = int(raw_nxt_ctx or 0)
    else:
        next_ctx = int(state.get("next_context_length") or 0)

    return {
        "plan": plan,
        "clip_index": clip_index,
        "context_length": ctx,
        "next_context_length": next_ctx,
        "shot": shot,
    }


def resolve_head_drop(
    mode: str,
    head_drop_frames: int,
    clip_index: int,
    context_length: int,
    next_context_length: int,
    min_frames: int,
) -> tuple[int, bool, str]:
    """返回 (actual_drop, clamped, reason)。"""
    mode = str(mode or "auto_on_cold_start")
    if mode not in MODES:
        raise ValueError(f"P1_ChainHeadDrop: 未知 mode={mode!r}，可选 {MODES}")

    requested = max(0, min(int(head_drop_frames or 0), MAX_HEAD_DROP))
    if mode == "off" or requested <= 0:
        return 0, False, f"skip(mode={mode}, req={requested})"

    if mode == "always":
        want = True
        reason = f"always(ctx={context_length})"
    else:
        # auto_on_cold_start: 仅当首段或当前段 context_length == 0 时裁头；续接段强制不裁
        want = (int(clip_index) == 1) or (int(context_length) == 0)
        reason = f"cold_start(ctx={context_length})" if want else f"continuation(ctx={context_length})"

    if not want:
        return 0, False, reason

    min_keep = max(16, int(next_context_length) + 5)
    max_safe = max(0, int(min_frames) - min_keep)
    actual = min(requested, max_safe)
    clamped = actual < requested
    return actual, clamped, reason


def slice_audio_head(audio: dict, drop_frames: int, fps: float = DEFAULT_FPS) -> tuple[dict, int, int]:
    """非原地裁切音频开头 drop_frames 对应的采样点，返回 (new_audio, drop_samples, kept_samples)。"""
    if not isinstance(audio, dict) or "waveform" not in audio:
        return audio, 0, 0
    sr = int(audio.get("sample_rate") or 0)
    wf = audio["waveform"]
    total = int(wf.shape[-1])
    if drop_frames <= 0 or sr <= 0 or total <= 0:
        return audio, 0, total
    drop_samples = int(round(int(drop_frames) / float(fps) * sr))
    drop_samples = max(0, min(drop_samples, total))
    out = dict(audio)
    out["waveform"] = wf[..., drop_samples:]
    return out, drop_samples, int(out["waveform"].shape[-1])


# --------------------------------------------------------------------------- #
# ComfyUI 节点
# --------------------------------------------------------------------------- #
class P1_ChainHeadDrop:
    """链引擎冷启动段砍头节点（去首帧胶囊/冷启动过渡，三路画面+音频同步，绝不触碰 sampled_latent）。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "state": ("H3_CHAIN_STATE", {
                    "tooltip": "接 [1799] H3链引擎核心循环 的 state 输出，用于判断当前段是否为冷启动/硬切段并同步帧数账。",
                }),
                "images": ("IMAGE", {
                    "tooltip": "接 [1811] P1_ChainTailDrop 输出的一采画面 images。",
                }),
                "upscaled_images": ("IMAGE", {
                    "tooltip": "接 [1696] GetVideoComponents 输出的 1.5x 超分成片画面。",
                }),
                "audio": ("AUDIO", {
                    "tooltip": "接 [1811] P1_ChainTailDrop 输出的音轨 audio。",
                }),
                "head_drop_frames": ("INT", {
                    "default": DEFAULT_HEAD_DROP,
                    "min": 0,
                    "max": MAX_HEAD_DROP,
                    "step": 1,
                    "tooltip": "冷启动段开头裁掉多少帧（默认 12 帧 = 0.50s @24fps）。",
                }),
                "mode": (MODES, {
                    "default": "auto_on_cold_start",
                    "tooltip": "auto_on_cold_start=仅首段或 context_length==0 时裁头（续接段自动跳过）；"
                               "always=每段都裁；off=关闭（原样透传）。",
                }),
            },
            "optional": {
                "fps": ("FLOAT", {
                    "default": DEFAULT_FPS,
                    "min": 1.0,
                    "max": 120.0,
                    "step": 0.01,
                    "tooltip": "视频帧率，用于精确换算音频裁切采样点数（默认 24.0）。",
                }),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "AUDIO", "INT", "STRING")
    RETURN_NAMES = ("images", "upscaled_images", "audio", "actual_drop", "info")
    OUTPUT_TOOLTIPS = (
        "裁头后的一采画面 → 接 [1799].images。",
        "裁头后的 1.5x 超分成片画面 → 接 [1799].images_1。",
        "同步裁头后的音轨 → 接 [1799].audio。",
        "本段实际裁掉的头帧数（0=原样透传）。",
        "可读日志摘要（段号、判定、裁切帧数与输出帧数）。",
    )
    FUNCTION = "apply"
    CATEGORY = "conditioning/minimax/P1_Bridge"
    DESCRIPTION = (
        "冷启动段砍头节点（零侵入第三方插件）：仅在首段或 context_length==0 的独立硬切段，"
        "同步裁掉 images / upscaled_images / audio 开头 N 帧（默认 12 帧 = 0.50s），"
        "去除白模胶囊残留与冷启动过渡帧；绝不触碰 sampled_latent。"
    )

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("NaN")

    def apply(
        self,
        state,
        images,
        upscaled_images,
        audio,
        head_drop_frames=DEFAULT_HEAD_DROP,
        mode="auto_on_cold_start",
        fps=DEFAULT_FPS,
    ):
        fps_val = float(fps if fps is not None else DEFAULT_FPS)
        img_n = int(images.shape[0])
        up_n = int(upscaled_images.shape[0])
        min_frames = min(img_n, up_n)

        ctx_info = extract_state_context(state)
        clip_index = ctx_info["clip_index"]
        ctx_len = ctx_info["context_length"]
        next_ctx = ctx_info["next_context_length"]
        plan = ctx_info["plan"]

        actual_drop, clamped, reason = resolve_head_drop(
            mode=mode,
            head_drop_frames=head_drop_frames,
            clip_index=clip_index,
            context_length=ctx_len,
            next_context_length=next_ctx,
            min_frames=min_frames,
        )

        if actual_drop <= 0:
            clamp_note = f" [clamped: min_frames={min_frames}, need>={max(16, next_ctx + 5)}]" if clamped else ""
            text = f"clip={clip_index} {reason} -> head_drop=0f (0.00s), out={min_frames}f{clamp_note}"
            _LOG.info("[P1_ChainHeadDrop] %s", text)
            print("[P1_ChainHeadDrop] " + text, flush=True)
            return (images, upscaled_images, audio, 0, text)

        out_images = images[actual_drop:]
        out_upscaled = upscaled_images[actual_drop:]
        out_audio, drop_samples, kept_samples = slice_audio_head(audio, actual_drop, fps=fps_val)

        if isinstance(plan, dict):
            mutate_plan_for_drop(plan, clip_index, actual_drop)

        out_frames = int(out_images.shape[0])
        drop_sec = actual_drop / fps_val
        clamp_note = f" [clamped from {int(head_drop_frames)}f]" if clamped else ""
        text = (
            f"clip={clip_index} {reason} -> head_drop={actual_drop}f ({drop_sec:.2f}s), "
            f"out={out_frames}f (up={int(out_upscaled.shape[0])}f, audio_drop={drop_samples}, kept={kept_samples})"
            f"{clamp_note}"
        )
        _LOG.info("[P1_ChainHeadDrop] %s", text)
        print("[P1_ChainHeadDrop] " + text, flush=True)
        return (out_images, out_upscaled, out_audio, actual_drop, text)


NODE_CLASS_MAPPINGS = {
    "P1_ChainHeadDrop": P1_ChainHeadDrop,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "P1_ChainHeadDrop": "P1 链引擎冷启动砍头（去首帧过渡）",
}
