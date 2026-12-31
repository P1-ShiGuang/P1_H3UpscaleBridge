"""Standalone unit tests for P1_ChainHeadDrop (4 scenarios + safety clamp + non-in-place)."""
import importlib.util
import os
import sys
import types
import unittest

import torch

PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_head_drop_module():
    """Import P1_H3UpscaleBridge.chain_head_drop without executing ComfyUI startup hooks."""
    pkg_name = "P1_H3UpscaleBridge_testpkg"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [PKG_DIR]
        sys.modules[pkg_name] = pkg

    for mod_short in ("chain_tail_drop", "chain_head_drop"):
        full_name = f"{pkg_name}.{mod_short}"
        if full_name not in sys.modules:
            spec = importlib.util.spec_from_file_location(
                full_name, os.path.join(PKG_DIR, f"{mod_short}.py")
            )
            mod = importlib.util.module_from_spec(spec)
            sys.modules[full_name] = mod
            spec.loader.exec_module(mod)
    return sys.modules[f"{pkg_name}.chain_head_drop"]


MOD = _load_head_drop_module()
P1_ChainHeadDrop = MOD.P1_ChainHeadDrop


def _make_media(n_frames: int, sr: int = 32000, fps: float = 24.0):
    imgs = torch.arange(n_frames, dtype=torch.float32).view(n_frames, 1, 1, 1).expand(n_frames, 4, 4, 3).clone()
    up_imgs = torch.arange(n_frames, dtype=torch.float32).view(n_frames, 1, 1, 1).expand(n_frames, 6, 6, 3).clone()
    n_samples = int(round(n_frames / fps * sr))
    wf = torch.arange(n_samples, dtype=torch.float32).view(1, 1, n_samples).expand(1, 2, n_samples).clone()
    audio = {"waveform": wf, "sample_rate": sr}
    return imgs, up_imgs, audio


class TestP1ChainHeadDrop(unittest.TestCase):
    def setUp(self):
        self.node = P1_ChainHeadDrop()

    def test_scenario_1_s01_cold_start_124f(self):
        """场景 1：s01 (clip_index=1, context_length=0, 124f) -> 裁 12f 输出 112f，音频少 0.50s。"""
        imgs, up_imgs, audio = _make_media(124, sr=32000, fps=24.0)
        orig_samples = audio["waveform"].shape[-1]
        state = {
            "index": 1,
            "plan": {
                "total_delivered_frames": 304,
                "shots": [
                    {"id": "s01", "raw_frames": 124, "delivered_frames": 124, "context_length": 0},
                    {"id": "s02", "raw_frames": 107, "delivered_frames": 107, "context_length": 0, "generation_start_frame": 124},
                    {"id": "s03", "raw_frames": 124, "delivered_frames": 85, "context_length": 39, "generation_start_frame": 231},
                ],
            },
        }
        out_img, out_up, out_aud, drop, info = self.node.apply(
            state=state, images=imgs, upscaled_images=up_imgs, audio=audio,
            head_drop_frames=12, mode="auto_on_cold_start", fps=24.0,
        )
        self.assertEqual(drop, 12)
        self.assertEqual(out_img.shape[0], 112)
        self.assertEqual(out_up.shape[0], 112)
        self.assertEqual(int(out_img[0, 0, 0, 0].item()), 12)
        self.assertEqual(int(out_up[0, 0, 0, 0].item()), 12)
        dropped_sec = (orig_samples - out_aud["waveform"].shape[-1]) / 32000.0
        self.assertAlmostEqual(dropped_sec, 0.50, places=4)
        self.assertEqual(out_aud["sample_rate"], 32000)
        # 输入未被原地修改
        self.assertEqual(imgs.shape[0], 124)
        self.assertEqual(audio["waveform"].shape[-1], orig_samples)
        # plan 帧数账同步更新
        self.assertEqual(state["plan"]["shots"][0]["delivered_frames"], 112)
        self.assertEqual(state["plan"]["total_delivered_frames"], 292)
        self.assertIn("head_drop=12f", info)

    def test_scenario_2_s02_cold_start_after_tail_drop_107f_next_ctx_39(self):
        """场景 2：s02 (clip_index=2, ctx=0, 107f, 下段 s03 ctx=39) -> 裁 12f 输出 95f (>= 39+5)。"""
        imgs, up_imgs, audio = _make_media(107, sr=32000, fps=24.0)
        state = {
            "index": 2,
            "plan": {
                "total_delivered_frames": 304,
                "shots": [
                    {"id": "s01", "raw_frames": 112, "delivered_frames": 112, "context_length": 0},
                    {"id": "s02", "raw_frames": 107, "delivered_frames": 107, "context_length": 0},
                    {"id": "s03", "raw_frames": 124, "delivered_frames": 85, "context_length": 39},
                ],
            },
        }
        out_img, out_up, out_aud, drop, info = self.node.apply(
            state=state, images=imgs, upscaled_images=up_imgs, audio=audio,
            head_drop_frames=12, mode="auto_on_cold_start", fps=24.0,
        )
        self.assertEqual(drop, 12)
        self.assertEqual(out_img.shape[0], 95)
        self.assertEqual(out_up.shape[0], 95)
        self.assertGreaterEqual(out_img.shape[0], 39 + 5)
        self.assertIn("clip=2", info)
        self.assertIn("out=95f", info)

    def test_scenario_3_s03_continuation_masked_av_ctx_39_passthrough(self):
        """场景 3：s03 (clip_index=3, masked_av, ctx=39) -> actual_drop=0 原样透传。"""
        imgs, up_imgs, audio = _make_media(124, sr=32000, fps=24.0)
        state = {
            "index": 3,
            "plan": {
                "total_delivered_frames": 292,
                "shots": [
                    {"id": "s01", "raw_frames": 112, "delivered_frames": 112, "context_length": 0},
                    {"id": "s02", "raw_frames": 95, "delivered_frames": 95, "context_length": 0},
                    {"id": "s03", "raw_frames": 124, "delivered_frames": 85, "continuation_mode": "masked_av", "context_length": 39},
                ],
            },
        }
        out_img, out_up, out_aud, drop, info = self.node.apply(
            state=state, images=imgs, upscaled_images=up_imgs, audio=audio,
            head_drop_frames=12, mode="auto_on_cold_start", fps=24.0,
        )
        self.assertEqual(drop, 0)
        self.assertIs(out_img, imgs)
        self.assertIs(out_up, up_imgs)
        self.assertIs(out_aud, audio)
        self.assertIn("head_drop=0f", info)

    def test_scenario_4_off_or_zero_frames_passthrough(self):
        """场景 4：mode='off' 或 head_drop_frames=0 -> 原样透传。"""
        imgs, up_imgs, audio = _make_media(124)
        state = {"index": 1, "plan": {"shots": [{"id": "s01", "raw_frames": 124, "delivered_frames": 124}]}}
        for mode, hdrop in (("off", 12), ("auto_on_cold_start", 0), ("always", 0)):
            out_img, out_up, out_aud, drop, _ = self.node.apply(
                state=state, images=imgs, upscaled_images=up_imgs, audio=audio,
                head_drop_frames=hdrop, mode=mode, fps=24.0,
            )
            self.assertEqual(drop, 0)
            self.assertIs(out_img, imgs)
            self.assertIs(out_up, up_imgs)
            self.assertIs(out_aud, audio)

    def test_safety_clamp_when_video_short(self):
        """安全下限保护：剩余帧数不低于 max(16, next_context_length + 5)。"""
        imgs, up_imgs, audio = _make_media(50)
        state = {
            "index": 1,
            "plan": {
                "shots": [
                    {"id": "s01", "raw_frames": 50, "delivered_frames": 50, "context_length": 0},
                    {"id": "s02", "raw_frames": 124, "delivered_frames": 85, "context_length": 39},
                ],
            },
        }
        out_img, out_up, _, drop, info = self.node.apply(
            state=state, images=imgs, upscaled_images=up_imgs, audio=audio,
            head_drop_frames=12, mode="auto_on_cold_start", fps=24.0,
        )
        # min_keep = max(16, 39 + 5) = 44 -> max_safe = 50 - 44 = 6
        self.assertEqual(drop, 6)
        self.assertEqual(out_img.shape[0], 44)
        self.assertEqual(out_up.shape[0], 44)
        self.assertIn("clamped", info)


if __name__ == "__main__":
    unittest.main(verbosity=2)
