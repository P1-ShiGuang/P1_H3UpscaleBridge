"""P1_WhiteboxRouter: 白模参考视频路由节点（Blender 多机位连拍 / 单条长白模切片 / 旁路透传）。

插在 BundleOut 的 ref_video 输出与 MiniMaxH3ReferenceToVideo 的 ref_videos.ref_video_0 之间：
- multi_shot_folder: 扫描文件夹内视频（自然排序），按 clip_index（1-based，同链引擎语义）取第 N 条；
- single_long_slice: 对单条长白模按 0-based 段号切片，start = (clip_index-1) * max(1, length - overlap_frames)，
  用 seek 只解码当前段需要的帧，不把整条长视频读进内存；
- bypass（或 video_path 留空）: 透传 fallback_video，保持原工作流行为。

不修改任何核心或第三方文件；仅新增本节点并由 P1_H3UpscaleBridge 包统一注册。
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any, Optional

import numpy as np
import torch

_LOG = logging.getLogger("P1_H3UpscaleBridge.WhiteboxRouter")

VIDEO_EXTS = (".mp4", ".mov", ".mkv", ".webm")
MODES = ["multi_shot_folder", "single_long_slice", "bypass"]
MAX_FRAMES_MODES = ["match_length", "keep_source"]
DEFAULT_OVERLAP = 39
DEFAULT_TAIL_DROP = 17   # 与 P1_ChainTailDrop 默认一致；single_long_slice 步长 = length - overlap - tail_drop


def _natural_key(name: str):
    """Natural sort key: shot_2.mp4 < shot_10.mp4."""
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", name)]


def _clean_path(value: Any) -> str:
    text = str(value or "").strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ("'", '"'):
        text = text[1:-1]
    return os.path.expandvars(os.path.expanduser(text)) if text else ""


def _list_videos(folder: str) -> list[str]:
    if not os.path.isdir(folder):
        raise ValueError(f"P1_WhiteboxRouter: multi_shot_folder 路径不存在或不是文件夹: {folder!r}")
    names = [
        n for n in os.listdir(folder)
        if os.path.isfile(os.path.join(folder, n)) and n.lower().endswith(VIDEO_EXTS)
    ]
    names.sort(key=_natural_key)
    if not names:
        raise ValueError(
            f"P1_WhiteboxRouter: 文件夹里没有找到视频 ({'/'.join(VIDEO_EXTS)}): {folder!r}"
        )
    return [os.path.join(folder, n) for n in names]


# --------------------------------------------------------------------------- #
# 视频解码（优先 PyAV，失败回退 OpenCV）
# --------------------------------------------------------------------------- #
def _decode_av(path: str, start: int = 0, count: Optional[int] = None) -> tuple[list[np.ndarray], dict]:
    """Decode frames [start, start+count) with PyAV. Returns (frames, meta).

    seek 后若因 pts/关键帧定位落到 start 之后（不精确），自动回退为从头部顺序解码，
    保证单条长片切片永远取到准确的那一段。
    """
    import av

    meta: dict[str, Any] = {"reader": "av", "fps": None}
    with av.open(path) as probe:
        pst = probe.streams.video[0]
        fps0 = float(pst.average_rate) if pst.average_rate else 0.0
        can_seek = start > 0 and pst.time_base is not None and fps0 > 0

    for do_seek in ([True, False] if can_seek else [False]):
        frames: list[np.ndarray] = []
        overshoot = False
        with av.open(path) as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            fps = float(stream.average_rate) if stream.average_rate else fps0
            tb = stream.time_base
            start_time = int(stream.start_time) if stream.start_time is not None else 0
            meta["fps"] = fps
            if do_seek:
                target = start_time + int(round(max(0, start - 1) / fps / tb))
                try:
                    container.seek(target, backward=True, any_frame=False, stream=stream)
                except Exception as exc:
                    _LOG.debug("P1_WhiteboxRouter: seek failed (%s), sequential decode", exc)
                    continue
            cursor = -1
            for frame in container.decode(stream):
                if tb is not None and frame.pts is not None and fps > 0:
                    idx = int(round(float((frame.pts - start_time) * tb) * fps))
                elif not do_seek:
                    idx = cursor + 1
                else:
                    overshoot = True  # seek 段无 pts，无法确认定位 → 顺序重来
                    break
                cursor = idx
                if idx < start:
                    continue
                if not frames and idx > start:
                    overshoot = True
                    break
                frames.append(frame.to_ndarray(format="rgb24"))
                if count is not None and len(frames) >= count:
                    break
        if not overshoot:
            return frames, meta
        _LOG.info("P1_WhiteboxRouter: seek 定位不准（start=%d），改为从头顺序解码: %s",
                  start, os.path.basename(path))
    return [], meta


def _decode_cv2(path: str, start: int = 0, count: Optional[int] = None) -> tuple[list[np.ndarray], dict]:
    import cv2

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"P1_WhiteboxRouter: 无法打开视频: {path!r}")
    frames: list[np.ndarray] = []
    meta: dict[str, Any] = {"reader": "cv2", "total": int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0),
                            "fps": float(cap.get(cv2.CAP_PROP_FPS) or 0.0)}
    if start > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, float(start))
    while count is None or len(frames) < count:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames, meta


def _decode(path: str, start: int = 0, count: Optional[int] = None) -> tuple[list[np.ndarray], dict]:
    try:
        frames, meta = _decode_av(path, start=start, count=count)
        if frames:
            return frames, meta
    except Exception as exc:
        _LOG.info("P1_WhiteboxRouter: PyAV 解码失败，回退 cv2: %s", exc)
    return _decode_cv2(path, start=start, count=count)


def _to_image_tensor(frames: list[np.ndarray]) -> torch.Tensor:
    arr = np.stack(frames, axis=0).astype(np.float32) / 255.0
    return torch.from_numpy(arr)


def _probe_total_frames(path: str) -> Optional[int]:
    """Cheap frame-count probe (for info only; None if unknown)."""
    try:
        import av
        with av.open(path) as c:
            st = c.streams.video[0]
            if st.frames:
                return int(st.frames)
            dur = float(st.duration * st.time_base) if st.duration and st.time_base else None
            if dur and st.average_rate:
                return int(round(dur * float(st.average_rate)))
    except Exception:
        pass
    return None


class P1_WhiteboxRouter:
    """白模参考视频路由：多机位文件夹 / 单条长视频切片 / 旁路透传。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip_index": ("INT", {
                    "forceInput": True,
                    "tooltip": "接 [1799] H3链引擎核心循环 的 clip_index（1-based 段号）。",
                }),
                "length": ("INT", {
                    "forceInput": True,
                    "tooltip": "接 [1799] 的 length（本段 RAW 帧数，17k+5）。",
                }),
                "mode": (MODES, {
                    "default": "bypass",
                    "tooltip": "multi_shot_folder=Blender多机位文件夹；single_long_slice=单条长白模切片；bypass=透传原 ref_video。",
                }),
                "video_path": ("STRING", {
                    "default": "",
                    "tooltip": "multi_shot_folder 填文件夹路径；single_long_slice 填单条长白模视频路径；留空等同 bypass。",
                }),
                "overlap_frames": ("INT", {
                    "default": DEFAULT_OVERLAP, "min": 0, "max": 120,
                    "tooltip": "仅 single_long_slice 生效：段间重叠帧数（步长 = max(1, length - overlap_frames)）。",
                }),
                "max_frames_mode": (MAX_FRAMES_MODES, {
                    "default": "match_length",
                    "tooltip": "match_length=截断/尾帧补齐到本段 length；keep_source=保持源视频帧数。",
                }),
                "tail_drop_frames": ("INT", {
                    "default": DEFAULT_TAIL_DROP, "min": 0, "max": 68,
                    "tooltip": "仅 single_long_slice 生效：与 [P1_ChainTailDrop] 的 tail_drop_frames 保持一致；"
                               "切片步长 = max(1, length - overlap_frames - tail_drop_frames)，"
                               "让长白模的下一段正好从“上一段真交付帧”之后接上（默认 17）。",
                }),
            },
            "optional": {
                "fallback_video": ("IMAGE", {
                    "tooltip": "接原 ref_video_0（[1791].output_10）。bypass 或未填路径时直接透传。",
                }),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("ref_video_0", "info")
    OUTPUT_TOOLTIPS = (
        "路由后的白模参考视频 [N,H,W,3] float32 0..1，接 [1672] ref_videos.ref_video_0。",
        "本段加载信息：模式 / 文件名 / 帧范围 / 输出帧数。",
    )
    FUNCTION = "route"
    CATEGORY = "conditioning/minimax/P1_Bridge"
    DESCRIPTION = (
        "不带任何模型的白模参考视频路由："
        "① Blender 多机位连拍 → 按 clip_index 取第 N 个机位文件；"
        "② 1.0 单条长白模 → 按段号 seek 切片；"
        "③ bypass → 透传原 ref_video，原工作流 100% 兼容。"
    )

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        parts = [str(kwargs.get(k)) for k in
                 ("clip_index", "length", "mode", "video_path", "overlap_frames", "max_frames_mode",
                  "tail_drop_frames")]
        path = _clean_path(kwargs.get("video_path"))
        if path:
            try:
                parts.append(str(os.path.getmtime(path)))
            except OSError:
                if os.path.isdir(path):
                    try:
                        parts.append("|".join(f"{n}:{os.path.getmtime(os.path.join(path, n))}"
                                              for n in sorted(os.listdir(path), key=_natural_key)))
                    except OSError:
                        pass
        return "|".join(parts)

    # ------------------------------------------------------------------ #
    def route(
        self,
        clip_index: int,
        length: int,
        mode: str = "bypass",
        video_path: str = "",
        overlap_frames: int = DEFAULT_OVERLAP,
        max_frames_mode: str = "match_length",
        fallback_video: Optional[torch.Tensor] = None,
        tail_drop_frames: int = DEFAULT_TAIL_DROP,
    ):
        clip_index = int(clip_index)
        length = int(length)
        path = _clean_path(video_path)
        mode = str(mode or "bypass")

        if mode == "bypass" or not path:
            if fallback_video is None:
                raise ValueError(
                    "P1_WhiteboxRouter: bypass/空路径 且 fallback_video 未连接或无数据。"
                    "请接 [1791].output_10 或填写 video_path。"
                )
            shape = tuple(int(x) for x in fallback_video.shape)
            info = f"bypass | fallback_video {shape} -> out={shape} (原样透传)"
            _LOG.info("P1_WhiteboxRouter: %s", info)
            return (fallback_video, info)

        if mode == "multi_shot_folder":
            files = _list_videos(path)
            # clip_index 在链引擎里是 1-based（MiniMaxH3ChainCurrent: "One-based scene number"）
            if clip_index < 1 or clip_index > len(files):
                raise ValueError(
                    f"P1_WhiteboxRouter: multi_shot_folder 只有 {len(files)} 个视频，"
                    f"但当前段 clip_index={clip_index}（1-based）超出范围。"
                    f"文件夹: {path!r}；文件: {[os.path.basename(f) for f in files]}"
                )
            src = files[clip_index - 1]
            frames, _meta = _decode(src, start=0, count=None)
            if not frames:
                raise ValueError(f"P1_WhiteboxRouter: 解码 0 帧: {src!r}")
            desc = f"{os.path.basename(src)} (clip {clip_index}/{len(files)})"
        elif mode == "single_long_slice":
            if not os.path.isfile(path):
                raise ValueError(f"P1_WhiteboxRouter: single_long_slice 视频文件不存在: {path!r}")
            stride = max(1, length - int(overlap_frames) - max(0, int(tail_drop_frames)))
            idx0 = clip_index - 1  # 0-based 段号
            start = idx0 * stride
            need = max(1, length)
            frames, _meta = _decode(path, start=start, count=need)
            if not frames:
                raise ValueError(
                    f"P1_WhiteboxRouter: single_long_slice 起始帧 {start} 已超出视频末尾或解码为空: {path!r}"
                )
            desc = (f"{os.path.basename(path)} slice idx0={idx0} "
                    f"[{start}..{start + len(frames) - 1}] (step={stride}, overlap={int(overlap_frames)}, "
                    f"tail_drop={max(0, int(tail_drop_frames))})")
        else:
            raise ValueError(f"P1_WhiteboxRouter: 未知 mode={mode!r}，可选 {MODES}")

        src_n = len(frames)
        hint = _probe_total_frames(src if mode == "multi_shot_folder" else path) if mode != "" else None
        img = _to_image_tensor(frames)

        if str(max_frames_mode) == "match_length" and length > 0 and src_n != length:
            if src_n > length:
                img = img[:length]
            else:
                pad = img[-1:].repeat(length - src_n, 1, 1, 1)
                img = torch.cat([img, pad], dim=0)
        out_n, h, w = int(img.shape[0]), int(img.shape[1]), int(img.shape[2])
        info = (
            f"{mode} | {desc} | src={src_n}f"
            + (f"/{hint}f" if hint else "")
            + f" {w}x{h} -> out={out_n}f ({max_frames_mode})"
        )
        _LOG.info("P1_WhiteboxRouter: %s", info)
        return (img, info)


NODE_CLASS_MAPPINGS = {
    "P1_WhiteboxRouter": P1_WhiteboxRouter,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "P1_WhiteboxRouter": "P1 白模机位路由 (Blender多机位/长片切片)",
}
