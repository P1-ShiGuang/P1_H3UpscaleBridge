"""Core bridge node connecting ComfyUI-MiniMaxH3-Contex-Loop (ethanfel)
to ComfyUI-H3-Motion-Context SaveLatent + ChainUpscale (NikoDemon80).
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import sys
from typing import Any

try:
    import folder_paths
except ImportError:  # unit-test fallback outside ComfyUI
    folder_paths = None

_LOG = logging.getLogger("P1_H3UpscaleBridge")

STATE_TYPE = "H3_CHAIN_STATE"
UPSCALE_ROOT = "h3_chain_upscale"
BASE_PINS = {5, 22, 39, 56}
ALL_VALID_PINS = tuple(5 + 17 * k for k in range(15))  # 5, 22, 39, ..., 243


def _upscale_folder_name(rel_chain_folder: str) -> str:
    """Exact mirror of ComfyUI-H3-Motion-Context/upscale_plan.py:upscale_folder_name."""
    name = re.sub(r"[\\/:]+", "_", (rel_chain_folder or "").strip("\\/ "))
    name = re.sub(r"[^A-Za-z0-9._-]", "_", name)
    return name or "chain"


def _safe_token(text: Any, fallback: str = "run") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", str(text or "").strip())
    cleaned = cleaned.strip("._-")
    return cleaned[:48] if cleaned else fallback


def extend_motion_context_pins() -> bool:
    """In-memory extension of ComfyUI-H3-Motion-Context's PIN_LENGTHS_INT
    to accept all valid H3 17k+5 overlap lengths up to 243 frames.
    Never modifies any file on disk.
    """
    extended = False
    for mod_name, mod in list(sys.modules.items()):
        if mod is None:
            continue
        if mod_name.endswith(".upscale_plan") or mod_name == "upscale_plan":
            if hasattr(mod, "PIN_LENGTHS_INT"):
                cur = tuple(getattr(mod, "PIN_LENGTHS_INT"))
                if tuple(ALL_VALID_PINS) != cur:
                    setattr(mod, "PIN_LENGTHS_INT", ALL_VALID_PINS)
                extended = True
    return extended


def _link_or_copy(src: str, dst: str) -> None:
    """Create a zero-extra-space hardlink from src to dst; fall back to copy2."""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.lexists(dst):
        try:
            if os.path.samefile(src, dst):
                return
        except OSError:
            pass
        os.remove(dst)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _remove_if_exists(path: str) -> None:
    try:
        if os.path.lexists(path):
            os.remove(path)
    except OSError:
        pass


def _resolve_shot_dims(plan: dict[str, Any], shot: dict[str, Any]) -> tuple[int, int]:
    res = shot.get("resolution")
    if isinstance(res, dict) and res.get("width") and res.get("height"):
        return int(res["width"]), int(res["height"])
    w = int(shot.get("width") or plan.get("width") or 0)
    h = int(shot.get("height") or plan.get("height") or 0)
    return w, h


def _resolve_approved_prev_seed(
    state: dict[str, Any], prev_index: int, prev_shot: dict[str, Any]
) -> int:
    """Read the exact approved candidate seed from state['segments'] so
    multi-candidate Review Gate (candidate_count > 1) always pins the
    user-selected candidate rather than an overwritten candidate.
    """
    segments = state.get("segments") or []
    for seg in reversed(segments):
        if isinstance(seg, dict) and int(seg.get("index") or 0) == prev_index:
            if seg.get("seed") is not None:
                return int(seg["seed"])
    return int(prev_shot.get("seed") or 0)


def _find_prev_artifacts(
    out_dir: str, prev_rel_folder: str
) -> tuple[str | None, str | None]:
    """Return (low_res_safetensors, pass2_upscaled_latent) for the previous shot.
    Checks clip_00002 first (if prev shot was a continuation), then clip_00001.
    """
    prev_low_dir = os.path.join(out_dir, *prev_rel_folder.split("/"))
    prev_up_root = os.path.join(
        out_dir, UPSCALE_ROOT, _upscale_folder_name(prev_rel_folder)
    )
    for slot in (2, 1):
        low_file = os.path.join(prev_low_dir, "clip_%05d.safetensors" % slot)
        up_file = os.path.join(
            prev_up_root, "clip_%05d" % slot, "latent.safetensors"
        )
        if os.path.isfile(low_file) and os.path.isfile(up_file):
            return low_file, up_file
    return None, None


class P1_H3UpscaleBridge:
    """Bridge node: reads H3 Chain state and prepares an isolated 2-clip
    hardlink sandbox for NikoDemon80's SaveLatent ([1680]) & ChainUpscale ([1681]).
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "state": (STATE_TYPE, {
                    "tooltip": "来自 H3 链引擎子图 [1799] 的 state 输出。",
                }),
                "base_folder": ("STRING", {
                    "default": "h3_bridge",
                    "tooltip": "output/ 下的桥接沙箱根目录名（按 run_name 和段号自动隔离）。",
                }),
            },
            "optional": {
                "noise_seed": ("INT", {
                    "forceInput": True,
                    "tooltip": "可选：接入子图 [1799] 的 noise_seed，确保多候选审核（candidate_count>1）各候选独立隔离。",
                }),
            },
        }

    RETURN_TYPES = ("STRING", "INT", "INT", "INT", "STRING")
    RETURN_NAMES = ("filename_prefix", "clip_index", "pin_frames", "geiru_drop", "status")
    OUTPUT_TOOLTIPS = (
        "接到 [1680] SaveLatent 的 filename_prefix。",
        "接到 [1680] SaveLatent 的 clip_index（首段/cut(0) 为 1，续接段为 2）。",
        "接到 [1680] SaveLatent 的 pin_frames（自动匹配本段 context_length）。",
        "接到 [1680] SaveLatent 的 geiru_drop（固定为 0，中和面板 17 帧设置）。",
        "当前段桥接状态日志（接续/切场/分辨率变化/降级原因）。",
    )
    FUNCTION = "bridge"
    CATEGORY = "conditioning/minimax/P1_Bridge"
    DESCRIPTION = (
        "全功能桥接 ethanfel 链引擎 ([207]) 与 NikoDemon80 二采超分 ([1680]/[1681])："
        "支持 0/5/22/39/56 及全 17k+5 档位任意混排、章节变分辨率、多候选审核与断点续跑。"
    )

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("NaN")

    def bridge(
        self,
        state: dict[str, Any],
        base_folder: str = "h3_bridge",
        noise_seed: int | None = None,
        _output_dir_override: str | None = None,
    ):
        # 懒加载放行 90..243 大重叠档位
        pins_extended = extend_motion_context_pins()

        out_dir = _output_dir_override or (
            folder_paths.get_output_directory() if folder_paths else os.getcwd()
        )
        plan = state.get("plan") or {}
        shots = plan.get("shots") or []
        index = int(state.get("index") or state.get("clip_index") or 1)
        if not shots or index < 1 or index > len(shots):
            raise ValueError(
                f"P1_H3UpscaleBridge: invalid clip index {index} for {len(shots)} shots."
            )

        shot = shots[index - 1]
        run_name = _safe_token(plan.get("run_name") or "h3_chain", "h3_chain")
        base = _safe_token(base_folder or "h3_bridge", "h3_bridge")
        curr_seed = int(
            noise_seed if noise_seed is not None else (shot.get("seed") or 0)
        )

        # 读取经过 [207]/[208] 归一化后的有效 context_length
        raw_ctx = shot.get("context_length")
        if raw_ctx is None:
            raw_ctx = plan.get("context_length", 0)
        effective_ctx = 0 if index == 1 else int(raw_ctx or 0)

        rel_folder = f"{base}/{run_name}/s{index:03d}_sd{curr_seed}"
        filename_prefix = f"{rel_folder}/clip"
        curr_low_dir = os.path.join(out_dir, *rel_folder.split("/"))
        curr_up_root = os.path.join(
            out_dir, UPSCALE_ROOT, _upscale_folder_name(rel_folder)
        )
        os.makedirs(curr_low_dir, exist_ok=True)

        reason = ""
        # 1) 首段或 cut(0) 真换场
        if index == 1 or effective_ctx <= 0:
            reason = "FIRST" if index == 1 else "CUT(0)"
            # 清理可能残留的旧 clip_00002，保证作为干净的 clip_00001 运行
            _remove_if_exists(os.path.join(curr_low_dir, "clip_00002.safetensors"))
            status = f"S{index:02d}(sd={curr_seed}): {reason} -> clip_index=1, pin=0 [{rel_folder}]"
            _LOG.info("P1_H3UpscaleBridge: %s", status)
            return (filename_prefix, 1, 0, 0, status)

        # 2) 检查章节分辨率是否变化
        prev_shot = shots[index - 2]
        curr_dims = _resolve_shot_dims(plan, shot)
        prev_dims = _resolve_shot_dims(plan, prev_shot)
        if curr_dims != prev_dims:
            _remove_if_exists(os.path.join(curr_low_dir, "clip_00002.safetensors"))
            status = (
                f"S{index:02d}(sd={curr_seed}): RES_CHANGE {prev_dims}->{curr_dims} "
                f"-> clip_index=1, pin=0 [{rel_folder}]"
            )
            _LOG.info("P1_H3UpscaleBridge: %s", status)
            return (filename_prefix, 1, 0, 0, status)

        # 3) 检查重叠档位合法性（5..243 且 17k+5）
        allowed_pins = set(ALL_VALID_PINS) if pins_extended else BASE_PINS
        if effective_ctx not in allowed_pins:
            _remove_if_exists(os.path.join(curr_low_dir, "clip_00002.safetensors"))
            status = (
                f"S{index:02d}(sd={curr_seed}): UNSUPPORTED_PIN({effective_ctx}) "
                f"-> fallback clip_index=1, pin=0"
            )
            _LOG.warning("P1_H3UpscaleBridge: %s", status)
            return (filename_prefix, 1, 0, 0, status)

        # 4) 查找上一段已批准候选的 2x 高清 latent 与低清 latent
        prev_seed = _resolve_approved_prev_seed(state, index - 1, prev_shot)
        prev_rel_folder = f"{base}/{run_name}/s{index - 1:03d}_sd{prev_seed}"
        prev_low, prev_up = _find_prev_artifacts(out_dir, prev_rel_folder)
        if not prev_low or not prev_up:
            _remove_if_exists(os.path.join(curr_low_dir, "clip_00002.safetensors"))
            status = (
                f"S{index:02d}(sd={curr_seed}): PREV_MISSING({prev_rel_folder}) "
                f"-> fallback clip_index=1, pin=0"
            )
            _LOG.warning("P1_H3UpscaleBridge: %s", status)
            return (filename_prefix, 1, 0, 0, status)

        # 5) 硬链接上一段产物为当前沙箱的 clip_00001
        dst_low_1 = os.path.join(curr_low_dir, "clip_00001.safetensors")
        dst_up_1 = os.path.join(curr_up_root, "clip_00001", "latent.safetensors")
        _link_or_copy(prev_low, dst_low_1)
        _link_or_copy(prev_up, dst_up_1)

        mode = str(shot.get("continuation_mode") or plan.get("continuation_mode") or "guide")
        status = (
            f"S{index:02d}(sd={curr_seed}): PIN {mode}({effective_ctx}f) "
            f"<- S{index - 1:02d}(sd={prev_seed}) -> clip_index=2 [{rel_folder}]"
        )
        _LOG.info("P1_H3UpscaleBridge: %s", status)
        return (filename_prefix, 2, int(effective_ctx), 0, status)


NODE_CLASS_MAPPINGS = {
    "P1_H3UpscaleBridge": P1_H3UpscaleBridge,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "P1_H3UpscaleBridge": "P1 H3 链引擎二采桥接 (207↔1681)",
}
