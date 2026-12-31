"""End-to-end unit tests for P1_H3UpscaleBridge against real upscale_plan.py."""

import importlib.util
import os
import sys
import tempfile
from pathlib import Path

# Load bridge module directly
BRIDGE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BRIDGE_DIR))
import bridge as br

# Also load real ComfyUI-H3-Motion-Context/upscale_plan.py to verify real chain_pin/chain_drop!
MC_DIR = BRIDGE_DIR.parent / "ComfyUI-H3-Motion-Context"
spec = importlib.util.spec_from_file_location("h3_mc.upscale_plan", str(MC_DIR / "upscale_plan.py"))
upscale_plan = importlib.util.module_from_spec(spec)
sys.modules["h3_mc.upscale_plan"] = upscale_plan
spec.loader.exec_module(upscale_plan)


def _fake_save_and_upscale(out_dir: str, prefix: str, clip_idx: int, pin_frames: int, payload: bytes):
    """Simulate [1680] SaveLatent + [1681] ChainUpscale writing files on disk."""
    rel_folder = prefix.rsplit("/", 1)[0]
    low_dir = Path(out_dir) / Path(*rel_folder.split("/"))
    low_dir.mkdir(parents=True, exist_ok=True)
    low_file = low_dir / f"clip_{clip_idx:05d}.safetensors"
    low_file.write_bytes(payload)

    up_root = Path(out_dir) / "h3_chain_upscale" / br._upscale_folder_name(rel_folder)
    up_dir = up_root / f"clip_{clip_idx:05d}"
    up_dir.mkdir(parents=True, exist_ok=True)
    up_file = up_dir / "latent.safetensors"
    up_file.write_bytes(b"UP:" + payload)
    return low_file, up_file


def test_all_scenarios():
    node = br.P1_H3UpscaleBridge()

    with tempfile.TemporaryDirectory() as td:
        # 1. Mixed presets: s01 -> s02(39) -> s03(guide 22) -> s04(cut 0) -> s05(39) -> s06(res change) -> s07(90)
        plan = {
            "run_name": "test_mix",
            "width": 960,
            "height": 544,
            "continuation_mode": "masked_av",
            "context_length": 39,
            "shots": [
                {"id": "s01", "seed": 101},
                {"id": "s02", "seed": 102, "continuation_mode": "masked_av", "context_length": 39},
                {"id": "s03", "seed": 103, "continuation_mode": "guide", "context_length": 22},
                {"id": "s04", "seed": 104, "continuation_mode": "guide", "context_length": 0},
                {"id": "s05", "seed": 105, "continuation_mode": "masked_av", "context_length": 39},
                {"id": "s06", "seed": 106, "continuation_mode": "masked_av", "context_length": 39, "resolution": {"width": 1344, "height": 768}},
                {"id": "s07", "seed": 107, "continuation_mode": "masked_av", "context_length": 90, "resolution": {"width": 1344, "height": 768}},
            ],
        }
        segments = []

        # S01: first clip -> clip_index=1, pin=0, drop=0
        p1, idx1, pin1, drop1, st1 = node.bridge({"plan": plan, "index": 1, "segments": segments}, _output_dir_override=td)
        assert (idx1, pin1, drop1) == (1, 0, 0), (idx1, pin1, drop1)
        s1_low, s1_up = _fake_save_and_upscale(td, p1, idx1, pin1, b"S01_DATA")
        segments.append({"index": 1, "seed": 101})

        # S02: masked_av(39) -> clip_index=2, pin=39, drop=0, hardlinked to S01
        p2, idx2, pin2, drop2, st2 = node.bridge({"plan": plan, "index": 2, "segments": segments}, _output_dir_override=td)
        assert (idx2, pin2, drop2) == (2, 39, 0), (idx2, pin2, drop2)
        s2_up_1 = Path(td) / "h3_chain_upscale" / br._upscale_folder_name(p2.rsplit("/", 1)[0]) / "clip_00001" / "latent.safetensors"
        assert s2_up_1.read_bytes() == b"UP:S01_DATA"
        assert os.path.samefile(s1_up, s2_up_1), "Expected zero-copy hardlink!"
        _fake_save_and_upscale(td, p2, idx2, pin2, b"S02_DATA")
        segments.append({"index": 2, "seed": 102})

        # S03: guide(22) right after masked_av(39) -> clip_index=2, pin=22, hardlinked to S02!
        p3, idx3, pin3, drop3, st3 = node.bridge({"plan": plan, "index": 3, "segments": segments}, _output_dir_override=td)
        assert (idx3, pin3, drop3) == (2, 22, 0), (idx3, pin3, drop3)
        s3_up_1 = Path(td) / "h3_chain_upscale" / br._upscale_folder_name(p3.rsplit("/", 1)[0]) / "clip_00001" / "latent.safetensors"
        assert s3_up_1.read_bytes() == b"UP:S02_DATA"
        _fake_save_and_upscale(td, p3, idx3, pin3, b"S03_DATA")
        segments.append({"index": 3, "seed": 103})

        # S04: cut(0) -> clip_index=1, pin=0 (0-frame rewind!)
        p4, idx4, pin4, drop4, st4 = node.bridge({"plan": plan, "index": 4, "segments": segments}, _output_dir_override=td)
        assert (idx4, pin4, drop4) == (1, 0, 0), (idx4, pin4, drop4)
        _fake_save_and_upscale(td, p4, idx4, pin4, b"S04_DATA")
        segments.append({"index": 4, "seed": 104})

        # S05: masked_av(39) after cut(0) -> clip_index=2, pin=39, hardlinked to S04 (slot 1)!
        p5, idx5, pin5, drop5, st5 = node.bridge({"plan": plan, "index": 5, "segments": segments}, _output_dir_override=td)
        assert (idx5, pin5, drop5) == (2, 39, 0), (idx5, pin5, drop5)
        s5_up_1 = Path(td) / "h3_chain_upscale" / br._upscale_folder_name(p5.rsplit("/", 1)[0]) / "clip_00001" / "latent.safetensors"
        assert s5_up_1.read_bytes() == b"UP:S04_DATA"
        _fake_save_and_upscale(td, p5, idx5, pin5, b"S05_DATA")
        segments.append({"index": 5, "seed": 105})

        # S06: chapter resolution change (960x544 -> 1344x768) -> auto clip_index=1!
        p6, idx6, pin6, drop6, st6 = node.bridge({"plan": plan, "index": 6, "segments": segments}, _output_dir_override=td)
        assert (idx6, pin6, drop6) == (1, 0, 0) and "RES_CHANGE" in st6, (idx6, pin6, st6)
        _fake_save_and_upscale(td, p6, idx6, pin6, b"S06_DATA")
        segments.append({"index": 6, "seed": 106})

        # S07: large overlap 90 frames -> PIN_LENGTHS_INT extended in memory, clip_index=2, pin=90!
        assert 90 in upscale_plan.PIN_LENGTHS_INT and 243 in upscale_plan.PIN_LENGTHS_INT
        p7, idx7, pin7, drop7, st7 = node.bridge({"plan": plan, "index": 7, "segments": segments}, _output_dir_override=td)
        assert (idx7, pin7, drop7) == (2, 90, 0), (idx7, pin7, drop7)
        s7_up_1 = Path(td) / "h3_chain_upscale" / br._upscale_folder_name(p7.rsplit("/", 1)[0]) / "clip_00001" / "latent.safetensors"
        assert s7_up_1.read_bytes() == b"UP:S06_DATA"

        # 2. Multi-candidate Review Gate test:
        # S02 generates candidate A (seed=5001) and candidate B (seed=5002), user approves A (5001)!
        pa, idxa, pina, _, _ = node.bridge({"plan": plan, "index": 2, "segments": [{"index": 1, "seed": 101}]}, noise_seed=5001, _output_dir_override=td)
        _fake_save_and_upscale(td, pa, idxa, pina, b"CAND_A_5001")
        pb, idxb, pinb, _, _ = node.bridge({"plan": plan, "index": 2, "segments": [{"index": 1, "seed": 101}]}, noise_seed=5002, _output_dir_override=td)
        _fake_save_and_upscale(td, pb, idxb, pinb, b"CAND_B_5002")
        # Now S03 runs with approved candidate A (5001) in state["segments"]
        pm, idxm, pinm, _, stm = node.bridge(
            {"plan": plan, "index": 3, "segments": [{"index": 1, "seed": 101}, {"index": 2, "seed": 5001}]},
            noise_seed=6001, _output_dir_override=td
        )
        sm_up_1 = Path(td) / "h3_chain_upscale" / br._upscale_folder_name(pm.rsplit("/", 1)[0]) / "clip_00001" / "latent.safetensors"
        assert sm_up_1.read_bytes() == b"UP:CAND_A_5001", f"Picked wrong candidate: {sm_up_1.read_bytes()}"

        # 3. Missing previous artifact fallback (never crashes)
        pf, idxf, pinf, dropf, stf = node.bridge(
            {"plan": plan, "index": 2, "segments": [{"index": 1, "seed": 99999}]},
            noise_seed=7001, _output_dir_override=td
        )
        assert (idxf, pinf, dropf) == (1, 0, 0) and "PREV_MISSING" in stf

    print("ALL 9 BRIDGE SCENARIOS PASSED 100%!")


if __name__ == "__main__":
    test_all_scenarios()
