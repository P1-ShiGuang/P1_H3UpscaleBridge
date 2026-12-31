"""Unit tests for P1_ChainTailDrop (+ P1_WhiteboxRouter tail_drop_frames wiring).

Run with ComfyUI's Python from the ComfyUI root:
    ../.ext/python.exe custom_nodes/P1_H3UpscaleBridge/tests/test_chain_tail_drop.py
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

PLUGIN_DIR = Path(__file__).resolve().parent.parent
CUSTOM_NODES = PLUGIN_DIR.parent
COMFY_ROOT = CUSTOM_NODES.parent
for p in (str(COMFY_ROOT), str(CUSTOM_NODES), str(PLUGIN_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch  # noqa: E402

import chain_tail_drop as ctd  # noqa: E402


class FakeNested:
    """Mimics comfy.nested_tensor.NestedTensor (unbind + constructor(list))."""

    def __init__(self, tensors):
        self.tensors = list(tensors)

    def unbind(self):
        return self.tensors


def make_plan():
    return {
        "run_name": "t_taildrop",
        "shots": [
            {"id": "s01", "index": 1, "raw_frames": 90, "delivered_frames": 90,
             "generation_start_frame": 0, "audio_start_seconds": 0.0,
             "audio_duration_seconds": 3.75, "seed": 94001},
            {"id": "s02", "index": 2, "raw_frames": 90, "delivered_frames": 51,
             "generation_start_frame": 51, "audio_start_seconds": 2.125,
             "audio_duration_seconds": 3.75, "continuation_mode": "masked_av",
             "context_length": 39, "audio_context_length": 39, "video_blend_frames": 2,
             "seed": 94002},
        ],
        "compatibility": {"context_length": 39, "continuation_mode": "masked_av",
                          "video_blend_frames": 0},
        "total_delivered_frames": 141,
    }


def make_latent(t_video=27, t_audio=150):
    v = torch.arange(1 * 24 * t_video * 2 * 3, dtype=torch.float32).reshape(1, 24, t_video, 2, 3)
    a = torch.arange(1 * 32 * 2 * t_audio, dtype=torch.float32).reshape(1, 32, 2, t_audio)
    return {"samples": FakeNested([v, a]), "extra_key": "keep-me"}


def make_images(n=90):
    return torch.arange(n * 4 * 4 * 3, dtype=torch.float32).reshape(n, 4, 4, 3)


def make_audio(n_frames=90, sr=32000):
    n = int(round(n_frames / 24.0 * sr))
    return {"waveform": torch.arange(1 * 2 * n, dtype=torch.float32).reshape(1, 2, n),
            "sample_rate": sr}


def main():
    ok = []
    node = ctd.P1_ChainTailDrop()

    # ---------- 0) H3 步数换算（与 ComfyUI 公式/实测 checkpoint 一致） ----------
    assert ctd.video_latent_t(90) == 27 and ctd.video_latent_t(73) == 22 and ctd.video_latent_t(124) == 37
    assert ctd.audio_latent_t(90) == 150 and ctd.audio_latent_t(73) == 122 and ctd.audio_latent_t(124) == 207
    assert ctd.pixel_frames_from_latent_t(22) == 73 and ctd.pixel_frames_from_latent_t(27) == 90
    assert ctd.audio_samples(73, 32000) == 97333 and ctd.audio_samples(90, 32000) == 120000
    ok.append("换算公式: 90f->video T=27/audio T=150; 73f->T=22/122; pixel_frames(22)=73; 73f@32k=97333 samples")

    # ---------- 1) auto_before_continuation: clip1 砍 17，四路同步 + plan 账本 ----------
    plan = make_plan()
    state = {"plan": plan, "index": 1, "end_clip": 2}
    latent = make_latent()
    images = make_images(90)
    audio = make_audio(90)
    up = images * 1.0
    out_l, out_i, out_a, out_up, drop, info = node.apply(
        state, latent, images, audio, 17, "auto_before_continuation", up)
    assert drop == 17, drop
    assert out_i.shape[0] == 73 and torch.equal(out_i, images[:73])
    assert out_up.shape[0] == 73 and torch.equal(out_up, up[:73])
    wf = out_a["waveform"]
    assert int(wf.shape[-1]) == 97333, wf.shape
    assert torch.equal(wf, audio["waveform"][..., :97333])
    assert out_a["sample_rate"] == 32000
    v2, a2 = out_l["samples"].unbind()
    assert tuple(v2.shape) == (1, 24, 22, 2, 3), tuple(v2.shape)
    assert tuple(a2.shape) == (1, 32, 2, 122), tuple(a2.shape)
    assert out_l["extra_key"] == "keep-me", "latent 其它键必须保留"
    s = plan["shots"][0]
    assert s["raw_frames"] == 73 and s["delivered_frames"] == 73, s
    assert abs(s["audio_duration_seconds"] - 73 / 24.0) < 1e-9
    assert plan["total_delivered_frames"] == 124, plan["total_delivered_frames"]
    assert plan["shots"][1]["generation_start_frame"] == 34, plan["shots"][1]["generation_start_frame"]
    assert abs(plan["shots"][1]["audio_start_seconds"] - 34 / 24.0) < 1e-9
    assert plan["shots"][1]["delivered_frames"] == 51, "后续段 delivered 不应被动"
    for key in ("73f", "97333 samples", "T 27->22", "T 150->122", "plan raw (90, 73)"):
        assert key in info, (key, info)
    ok.append(f"auto clip1: drop=17, images/upscaled 90->73f, audio 120000->97333 samples, "
              f"latent video T 27->22 / audio T 150->122, plan raw/delivered 90->73, total 141->124, "
              f"clip2 generation_start 51->34")

    # ---------- 2) 末段不砍（pass-through 同一对象） ----------
    state2 = {"plan": plan, "index": 2, "end_clip": 2}
    im2 = make_images(90)
    au2 = make_audio(90)
    lt2 = make_latent()
    r = node.apply(state2, lt2, im2, au2, 17, "auto_before_continuation", im2)
    assert r[4] == 0 and r[0] is lt2 and r[1] is im2 and r[2] is au2 and r[3] is im2
    assert "不砍" in r[5] and "末段" in r[5], r[5]
    assert plan["shots"][1]["raw_frames"] == 90 and plan["shots"][1]["delivered_frames"] == 51
    ok.append("auto clip2(末段): drop=0 原样透传（同对象），plan 不再改动")

    # ---------- 3) 防双重砍尾：1681 已提前砍 17（upscaled=73）不再砍 ----------
    plan = make_plan()
    state = {"plan": plan, "index": 1, "end_clip": 2}
    im = make_images(90)
    up_already = make_images(73)
    r = node.apply(state, make_latent(), im, make_audio(90), 17, "auto_before_continuation", up_already)
    assert r[4] == 17 and r[3].shape[0] == 73 and torch.equal(r[3], up_already)
    assert "防双重" in r[5], r[5]
    ok.append("防双重: images=90 砍 17，upscaled=73（1681 已砍 17）保持 73 不二次砍")

    # ---------- 4) 下一段 guide(ctx=0) 硬切 -> 不砍 ----------
    plan_g0 = make_plan()
    plan_g0["shots"][1]["continuation_mode"] = "guide"
    plan_g0["shots"][1]["context_length"] = 0
    r = node.apply({"plan": plan_g0, "index": 1, "end_clip": 2}, make_latent(), make_images(90),
                   make_audio(90), 17, "auto_before_continuation", None)
    assert r[4] == 0 and plan_g0["shots"][0]["raw_frames"] == 90
    assert "不砍" in r[5]
    ok.append("auto next=guide(ctx0): 硬切不砍")

    # ---------- 5) 下一段 guide(ctx=22) -> 砍 ----------
    plan_g22 = make_plan()
    plan_g22["shots"][1]["continuation_mode"] = "guide"
    plan_g22["shots"][1]["context_length"] = 22
    r = node.apply({"plan": plan_g22, "index": 1, "end_clip": 2}, make_latent(), make_images(90),
                   make_audio(90), 17, "auto_before_continuation", None)
    assert r[4] == 17 and plan_g22["shots"][0]["raw_frames"] == 73
    ok.append("auto next=guide(ctx22): 砍 17")

    # ---------- 6) all_except_last / always / off ----------
    pl = make_plan()
    assert node.apply({"plan": pl, "index": 1, "end_clip": 2}, make_latent(), make_images(90),
                      make_audio(90), 17, "all_except_last", None)[4] == 17
    assert node.apply({"plan": make_plan(), "index": 2, "end_clip": 2}, make_latent(), make_images(90),
                      make_audio(90), 17, "all_except_last", None)[4] == 0
    pl_always = make_plan()
    r = node.apply({"plan": pl_always, "index": 2, "end_clip": 2}, make_latent(), make_images(90),
                   make_audio(90), 17, "always", make_images(90))
    assert r[4] == 17 and pl_always["shots"][1]["raw_frames"] == 73
    assert pl_always["shots"][1]["delivered_frames"] == 34, pl_always["shots"][1]
    assert pl_always["total_delivered_frames"] == 124
    pl_off = copy.deepcopy(make_plan())
    assert node.apply({"plan": pl_off, "index": 1, "end_clip": 2}, make_latent(), make_images(90),
                      make_audio(90), 17, "off", None)[4] == 0
    ok.append("模式: all_except_last(1->17, 2->0) / always(末段也砍, delivered 51->34) / off=0")

    # ---------- 7) 无 plan / tail_drop_frames=0 -> 透传 ----------
    r = node.apply({"index": 1}, make_latent(), make_images(90), make_audio(90), 17, "always", None)
    assert r[4] == 0 and "没有 plan" in r[5]
    r = node.apply({"plan": make_plan(), "index": 1, "end_clip": 2}, make_latent(), make_images(90),
                   make_audio(90), 0, "always", None)
    assert r[4] == 0
    ok.append("无 plan / tail_drop_frames=0: 透传 drop=0")

    # ---------- 8) 注册 + Router 新参数 ----------
    import P1_H3UpscaleBridge as pkg
    assert "P1_ChainTailDrop" in pkg.NODE_CLASS_MAPPINGS
    assert pkg.NODE_DISPLAY_NAME_MAPPINGS["P1_ChainTailDrop"].startswith("P1")
    req = pkg.NODE_CLASS_MAPPINGS["P1_WhiteboxRouter"].INPUT_TYPES()["required"]
    assert "tail_drop_frames" in req and req["tail_drop_frames"][1]["default"] == 17
    tdrop_req = pkg.NODE_CLASS_MAPPINGS["P1_ChainTailDrop"].INPUT_TYPES()["required"]
    assert tdrop_req["mode"][0] == ["auto_before_continuation", "all_except_last", "always", "off"]
    assert tdrop_req["tail_drop_frames"][1]["default"] == 17 and tdrop_req["tail_drop_frames"][1]["max"] == 68
    assert "upscaled_images" in pkg.NODE_CLASS_MAPPINGS["P1_ChainTailDrop"].INPUT_TYPES()["optional"]
    ok.append("注册: P1_ChainTailDrop 已挂进包；Router 新增 tail_drop_frames(default 17, 0..68)")

    print("=" * 78)
    for i, line in enumerate(ok, 1):
        print(f"OK[{i}] {line}")
    print("ALL PASS")


if __name__ == "__main__":
    main()
