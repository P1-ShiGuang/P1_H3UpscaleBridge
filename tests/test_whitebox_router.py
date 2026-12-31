"""Unit tests for P1_WhiteboxRouter (three modes + frame accuracy + registration).

Run with ComfyUI's Python from the ComfyUI root:
    ../.ext/python.exe custom_nodes/P1_H3UpscaleBridge/tests/test_whitebox_router.py
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

PLUGIN_DIR = Path(__file__).resolve().parent.parent
CUSTOM_NODES = PLUGIN_DIR.parent
COMFY_ROOT = CUSTOM_NODES.parent
for p in (str(COMFY_ROOT), str(CUSTOM_NODES), str(PLUGIN_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch  # noqa: E402

import whitebox_router as wb  # noqa: E402


# --------------------------------------------------------------------------- #
def _encode(path: str, n_frames: int, w: int = 64, h: int = 36, fps: int = 24) -> None:
    """Encode n_frames; frame k is a unique flat gray (k*37+11)%256 so frames are identifiable."""
    import av
    import numpy as np

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with av.open(path, "w") as c:
        st = c.add_stream("libx264", rate=fps)
        st.width, st.height = w, h
        st.options = {"crf": "18", "preset": "ultrafast", "g": "48"}
        for k in range(n_frames):
            v = (k * 37 + 11) % 256
            img = np.full((h, w, 3), v, dtype=np.uint8)
            img[:, : w // 4] = (k * 13) % 256  # left band: second signal
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            frame.pts = k
            for pkt in st.encode(frame):
                c.mux(pkt)
        for pkt in st.encode():
            c.mux(pkt)


def _gt_frames(path: str):
    """Ground truth: sequential full decode with PyAV."""
    import av
    out = []
    with av.open(path) as c:
        for f in c.decode(c.streams.video[0]):
            out.append(f.to_ndarray(format="rgb24").copy())
    return out


def _close(a: torch.Tensor, b) -> bool:
    import numpy as np
    if isinstance(b, list):
        b = np.stack(b, axis=0)
    bb = torch.from_numpy(np.asarray(b)).float() / 255.0
    return bool(torch.allclose(a, bb, atol=1e-6))


def main() -> None:
    node = wb.P1_WhiteboxRouter()
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        # ---------- fixtures ----------
        long_path = str(td / "long_whitebox.mp4")
        _encode(long_path, 300)
        gt = _gt_frames(long_path)
        assert len(gt) == 300, len(gt)

        folder = td / "multi_shot"
        folder.mkdir()
        shots = {"shot_1.mp4": 30, "shot_2.mp4": 40, "shot_10.mp4": 50}
        for name, n in shots.items():
            _encode(str(folder / name), n)
        gt_shots = {name: _gt_frames(str(folder / name)) for name in shots}

        ok = []

        # ---------- 1) bypass ----------
        fb = torch.rand(7, 36, 64, 3, dtype=torch.float32)
        img, info = node.route(1, 124, "bypass", "", 39, "match_length", fb)
        assert img is fb and "bypass" in info
        img, info = node.route(1, 124, "single_long_slice", "", 39, "match_length", fb)
        assert img is fb and "bypass" in info, "empty video_path should passthrough"
        try:
            node.route(1, 124, "bypass", "", 39, "match_length", None)
            raise AssertionError("bypass without fallback must raise")
        except ValueError as exc:
            assert "fallback_video" in str(exc)
        ok.append(f"bypass: passthrough({tuple(fb.shape)}) + empty-path passthrough + no-fallback raises")

        # ---------- 2) multi_shot_folder (natural order, 1-based clip_index, match_length) ----------
        img, info = node.route(1, 124, "multi_shot_folder", str(folder), 39, "match_length", None)
        assert tuple(img.shape) == (124, 36, 64, 3) and img.dtype == torch.float32
        assert float(img.min()) >= 0.0 and float(img.max()) <= 1.0
        assert _close(img[:30], gt_shots["shot_1.mp4"]), "clip 1 should be shot_1.mp4"
        assert _close(img[30:], gt_shots["shot_1.mp4"][-1]), "pad must repeat the last frame"
        img2, info2 = node.route(2, 40, "multi_shot_folder", str(folder), 39, "match_length", None)
        assert _close(img2, gt_shots["shot_2.mp4"]), "clip 2 should be shot_2.mp4"
        img3, info3 = node.route(3, 50, "multi_shot_folder", str(folder), 39, "match_length", None)
        assert _close(img3, gt_shots["shot_10.mp4"]), "clip 3 must be shot_10.mp4 (natural sort)"
        img4, info4 = node.route(1, 30, "multi_shot_folder", str(folder), 39, "keep_source", None)
        assert img4.shape[0] == 30
        try:
            node.route(4, 124, "multi_shot_folder", str(folder), 39, "match_length", None)
            raise AssertionError("clip_index out of range must raise")
        except ValueError as exc:
            assert "只有 3 个视频" in str(exc) and "clip_index=4" in str(exc)
        try:
            node.route(1, 124, "multi_shot_folder", str(td / "nope"), 39, "match_length", None)
            raise AssertionError("missing folder must raise")
        except ValueError as exc:
            assert "路径不存在" in str(exc)
        ok.append(f"multi_shot_folder: 1->shot_1(30f->pad124) 2->shot_2(40f) 3->shot_10(50f, 自然排序) | keep_source=30f | 越界/缺目录清晰报错 | info={info3!r}")

        # ---------- 3) single_long_slice (stride = length - overlap - tail_drop) ----------
        length, overlap = 124, 39
        stride = length - overlap - 17  # 默认 tail_drop_frames=17 -> 68
        assert stride == 68
        for clip_index in (1, 2, 3):
            img, info = node.route(clip_index, length, "single_long_slice", long_path, overlap, "match_length", None)
            start = (clip_index - 1) * stride
            assert img.shape[0] == length, (clip_index, img.shape)
            assert _close(img, gt[start:start + length]), f"slice clip {clip_index} mismatch at start={start}"
        assert "tail_drop=17" in info, info
        # 旧步长（tail_drop_frames=0 -> 85）仍可复现
        for clip_index in (1, 2):
            img, info0 = node.route(clip_index, length, "single_long_slice", long_path, overlap,
                                    "match_length", None, tail_drop_frames=0)
            start = (clip_index - 1) * (length - overlap)
            assert img.shape[0] == length and _close(img, gt[start:start + length])
        # 实测 B/C 同款：90 帧/段、context 39、tail_drop 17 -> 步长 34，第 2 段从第 34 帧切
        img, info90 = node.route(2, 90, "single_long_slice", long_path, 39, "match_length", None,
                                 tail_drop_frames=17)
        assert img.shape[0] == 90 and _close(img, gt[34:124]), "90f chain clip2 must start at frame 34"
        # truncate: length=100, overlap=39, tail_drop=0 -> stride=61 -> clip 2 starts at 61
        img, info = node.route(2, 100, "single_long_slice", long_path, 39, "match_length", None,
                               tail_drop_frames=0)
        assert img.shape[0] == 100 and _close(img, gt[61:161]), "truncate to length=100 mismatch"
        # tail short -> pad with last frame; keep_source keeps the short count
        img, info = node.route(3, 124, "single_long_slice", long_path, 0, "match_length", None,
                               tail_drop_frames=0)  # start=248, only 52 left
        assert img.shape[0] == 124
        assert _close(img[:52], gt[248:300]) and _close(img[52:], gt[299]), "tail pad mismatch"
        img, info_keep = node.route(3, 124, "single_long_slice", long_path, 0, "keep_source", None,
                                    tail_drop_frames=0)
        assert img.shape[0] == 52 and _close(img, gt[248:300])
        # start past EOF -> clear error
        try:
            node.route(9, 124, "single_long_slice", long_path, 39, "match_length", None)
            raise AssertionError("out-of-range slice must raise")
        except ValueError as exc:
            assert "超出视频末尾" in str(exc)
        try:
            node.route(1, 124, "single_long_slice", str(td / "missing.mp4"), 39, "match_length", None)
            raise AssertionError("missing file must raise")
        except ValueError as exc:
            assert "文件不存在" in str(exc)
        ok.append(f"single_long_slice: 默认 tail_drop=17 -> stride=68, clip1/2/3 start=0/68/136 帧级一致；"
                  f"legacy tail_drop=0 -> stride=85；90f/39/17 -> clip2 start=34；截断100、尾段补124、keep_source=52 均一致 | info={info90!r}")

        # ---------- 4) registration ----------
        import P1_H3UpscaleBridge as pkg
        assert "P1_WhiteboxRouter" in pkg.NODE_CLASS_MAPPINGS
        assert "P1_H3UpscaleBridge" in pkg.NODE_CLASS_MAPPINGS, "existing bridge node must stay registered"
        assert pkg.NODE_DISPLAY_NAME_MAPPINGS["P1_WhiteboxRouter"].startswith("P1")
        ok.append("registration: pkg.NODE_CLASS_MAPPINGS 含 P1_WhiteboxRouter + P1_H3UpscaleBridge；display="
                  + pkg.NODE_DISPLAY_NAME_MAPPINGS["P1_WhiteboxRouter"])

        print("=" * 78)
        for i, line in enumerate(ok, 1):
            print(f"OK[{i}] {line}")
        print("ALL PASS")


if __name__ == "__main__":
    main()
