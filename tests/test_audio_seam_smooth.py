"""Unit tests for P1_AudioSeamSmooth."""

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

PKG_PARENT = str(Path(__file__).resolve().parents[2])
if PKG_PARENT not in sys.path:
    sys.path.insert(0, PKG_PARENT)

from P1_H3UpscaleBridge import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
from P1_H3UpscaleBridge.audio_seam_smooth import (
    P1_AudioSeamSmooth,
    auto_detect_audio_seams,
    extract_cut_times_from_state,
    parse_manual_times,
)


class TestP1AudioSeamSmooth(unittest.TestCase):
    def _make_two_scene_audio(self, sr=32000, dur=6.0, cut=3.0):
        n = int(sr * dur)
        c = int(sr * cut)
        rng = np.random.default_rng(7)
        # Quiet scene 1 (-22 dB), loud booming scene 2 (-10 dB with strong 80Hz sub)
        s1 = rng.standard_normal((c, 2)).astype(np.float32) * 0.06
        t2 = np.arange(n - c, dtype=np.float32) / sr
        sub2 = np.sin(2 * np.pi * 80.0 * t2)[:, None] * 0.35
        s2 = rng.standard_normal((n - c, 2)).astype(np.float32) * 0.16 + sub2
        tc = np.vstack([s1, s2]).astype(np.float32)
        wf = torch.from_numpy(tc.T[None, :, :])  # [1, 2, T]
        return {"waveform": wf, "sample_rate": sr}

    def test_registration(self):
        self.assertIn("P1_AudioSeamSmooth", NODE_CLASS_MAPPINGS)
        self.assertIn("P1_AudioSeamSmooth", NODE_DISPLAY_NAME_MAPPINGS)

    def test_extract_cut_times_from_state(self):
        state = {
            "plan": {
                "fps": 24,
                "shots": [
                    {"id": "s01", "overlap_frames": 0, "audio_start_seconds": 0.0, "delivered_frames": 120},
                    {"id": "s02", "overlap_frames": 39, "audio_start_seconds": 5.0, "delivered_frames": 120},
                    {"id": "s03", "overlap_frames": 0, "audio_start_seconds": 10.0, "delivered_frames": 120},
                ],
            }
        }
        cuts = extract_cut_times_from_state(state, 15.0)
        self.assertEqual(cuts, [10.0])

    def test_parse_manual_times(self):
        self.assertEqual(parse_manual_times("8.92, 14.29，19.67; 99.0", 30.0), [8.92, 14.29, 19.67])

    def test_leveling_reduces_seam_jump(self):
        audio = self._make_two_scene_audio()
        sr = audio["sample_rate"]
        raw = audio["waveform"][0].numpy().mean(axis=0)
        raw_jump = abs(
            20 * np.log10(np.sqrt(np.mean(raw[int(3.1 * sr) : int(3.5 * sr)] ** 2)) + 1e-10)
            - 20 * np.log10(np.sqrt(np.mean(raw[int(2.5 * sr) : int(2.9 * sr)] ** 2)) + 1e-10)
        )

        node = P1_AudioSeamSmooth()
        out_audio, seams_str, info = node.process(
            audio=audio,
            mode="manual_times",
            cut_times_sec="3.0",
            seam_ms=140,
            level_scenes=True,
            sub_bass_smooth=0.35,
            transition_sfx_gain=0.0,
        )
        self.assertEqual(seams_str, "3.000")
        self.assertEqual(out_audio["waveform"].shape, audio["waveform"].shape)
        proc = out_audio["waveform"][0].numpy().mean(axis=0)
        proc_jump = abs(
            20 * np.log10(np.sqrt(np.mean(proc[int(3.1 * sr) : int(3.5 * sr)] ** 2)) + 1e-10)
            - 20 * np.log10(np.sqrt(np.mean(proc[int(2.5 * sr) : int(2.9 * sr)] ** 2)) + 1e-10)
        )
        self.assertLess(proc_jump, raw_jump * 0.65)
        self.assertLessEqual(float(out_audio["waveform"].abs().max()), 0.95)

    def test_auto_detect_and_bgm_and_whoosh(self):
        audio = self._make_two_scene_audio()
        mono = audio["waveform"][0].numpy().mean(axis=0)
        detected = auto_detect_audio_seams(mono, audio["sample_rate"])
        self.assertTrue(any(abs(c - 3.0) <= 0.25 for c in detected), f"detected={detected}")

        # Short mono BGM at different sample rate (48kHz) -> auto-resample + loop + mix
        bgm = {"waveform": torch.zeros((1, 1, 48000), dtype=torch.float32) + 0.05, "sample_rate": 48000}
        node = P1_AudioSeamSmooth()
        out_audio, _, info = node.process(
            audio=audio,
            mode="auto_detect",
            transition_sfx_gain=0.30,
            bgm_audio=bgm,
            bgm_volume_db=-18.0,
        )
        self.assertIn("bgm=mixed(-18.0dB)", info)
        self.assertEqual(out_audio["waveform"].shape, audio["waveform"].shape)

    def test_bypass_off(self):
        audio = self._make_two_scene_audio()
        node = P1_AudioSeamSmooth()
        out_audio, seams_str, info = node.process(audio=audio, mode="off")
        self.assertIs(out_audio, audio)
        self.assertEqual(seams_str, "")
        self.assertIn("bypass", info)


if __name__ == "__main__":
    unittest.main()
