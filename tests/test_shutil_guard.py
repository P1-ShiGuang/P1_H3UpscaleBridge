"""Unit tests for shutil_guard (launcher-injected shutil.rmtree IPC bypass).

Run with ComfyUI's Python from the ComfyUI root:
    ../.ext/python.exe custom_nodes/P1_H3UpscaleBridge/tests/test_shutil_guard.py
"""

from __future__ import annotations

import os
import shutil
import stat
import sys
import tempfile
from pathlib import Path

PLUGIN_DIR = Path(__file__).resolve().parent.parent
for p in (str(PLUGIN_DIR),):
    if p not in sys.path:
        sys.path.insert(0, p)

import shutil_guard as sg  # noqa: E402

ORIG = shutil.rmtree  # stdlib original, saved before any patching


def mk_tree(root: Path, readonly: bool = False) -> Path:
    (root / "a" / "b").mkdir(parents=True, exist_ok=True)
    (root / "a" / "f1.txt").write_text("x")
    f2 = root / "a" / "b" / "f2.txt"
    f2.write_text("y")
    if readonly:
        os.chmod(f2, stat.S_IREAD)  # read-only file (Windows needs chmod before unlink)
    return root


def t1_noop_on_clean_env():
    shutil.rmtree = ORIG
    r = sg.install_guard()
    assert r["action"] == "noop" and r["restored"] is False, r
    assert shutil.rmtree is ORIG
    print("OK[1] clean env -> noop")


def t2_restore_from_swl_like_closure():
    calls = []

    def patch_rmtree_wrapper(func, module):  # same closure shape as swlpatches.shutil.patch_rmtree

        def patched_rmtree(path, *args, **kwargs):
            calls.append(path)
            raise RuntimeError("simulated: FileOperation.delete IPC would block here")
            return func(path, *args, **kwargs)  # same closure shape as swl (func kept in closure)

        return patched_rmtree

    shutil.rmtree = patch_rmtree_wrapper(ORIG, shutil)
    r = sg.install_guard()
    assert r["action"] == "restored_from_closure" and r["restored"] is True, r
    assert sg._is_stdlib_rmtree(shutil.rmtree), "must be stdlib original again"
    with tempfile.TemporaryDirectory() as td:
        root = mk_tree(Path(td) / "tree")
        shutil.rmtree(root)
        assert not root.exists()
        # TemporaryDirectory 自身清理也发生在 with 退出时（动态查 shutil.rmtree → 还原后的原函数）
        t2 = Path(td) / "tdir"
        t2.mkdir()
        (t2 / "x").write_text("z")
    assert not t2.exists(), "TemporaryDirectory cleanup failed"
    assert calls == [], f"wrapper still called: {calls}"
    r2 = sg.install_guard()
    assert r2["action"] == "noop"
    print("OK[2] swl-like closure wrapper -> restored from closure; rmtree/TemporaryDirectory bypass it; idempotent")


def t3_fallback_when_no_original_in_closure():
    ns = {}
    code = compile(
        "def patched_rmtree(path, *a, **k):\n"
        "    raise RuntimeError('ipc')\n",
        "<enhanced_experience patches.shutil>",
        "exec",
    )
    exec(code, ns)
    shutil.rmtree = ns["patched_rmtree"]
    assert not sg._is_stdlib_rmtree(shutil.rmtree)
    r = sg.install_guard()
    assert r["action"] == "replaced_with_fallback" and r["restored"] is True, r
    with tempfile.TemporaryDirectory() as td:
        root = mk_tree(Path(td) / "tree", readonly=True)
        shutil.rmtree(root)
        assert not root.exists(), "fallback rmtree did not remove read-only nested tree"
        missing = Path(td) / "nope"
        raised = False
        try:
            shutil.rmtree(missing)
        except FileNotFoundError:
            raised = True
        assert raised, "fallback rmtree must raise FileNotFoundError for a missing path (stdlib contract)"
        shutil.rmtree(missing, ignore_errors=True)  # swallowed when ignore_errors=True
    print("OK[3] synthetic-filename wrapper, no original in closure -> fallback rmtree works on nested/read-only tree")


def t4_fallback_semantics():
    ns = {}
    exec(compile("def w(p,*a,**k):\n    raise RuntimeError('ipc')\n", "<swl>", "exec"), ns)
    shutil.rmtree = ns["w"]
    sg.install_guard()
    target = sg._safe_rmtree
    assert shutil.rmtree is target
    with tempfile.TemporaryDirectory() as td:
        # 1) plain file path is an error for rmtree (stdlib raises NotADirectoryError / OSError)
        f = Path(td) / "file.txt"
        f.write_text("hi")
        raised = False
        try:
            shutil.rmtree(f)
        except OSError:
            raised = True
        assert raised, "rmtree on a plain file should raise OSError"
        assert f.exists()
        # 2) ignore_errors=True swallows errors
        shutil.rmtree(f, ignore_errors=True)
        assert f.exists()
        # 3) onerror receives (func, path, exc_info)
        seen = []
        shutil.rmtree(f, onerror=lambda func, path, exc: seen.append((func.__name__, str(path))))
        assert seen and seen[0][0] == "rmdir", seen
        # 4) empty dir / nested dir works
        d = Path(td) / "d1" / "d2"
        d.mkdir(parents=True)
        (d / "q.bin").write_bytes(b"1")
        shutil.rmtree(Path(td) / "d1")
        assert not (Path(td) / "d1").exists()
    print("OK[4] fallback contract: file path raises, ignore_errors, onerror, nested removal")


def t5_init_calls_guard_first():
    src = (PLUGIN_DIR / "__init__.py").read_text(encoding="utf-8")
    idx_guard = src.find("_install_shutil_guard()")
    idx_bridge = src.find("from .bridge import")
    assert idx_guard != -1 and idx_bridge != -1 and idx_guard < idx_bridge, "guard must run before bridge import"
    print("OK[5] __init__.py runs install_guard() before other plugin imports")


if __name__ == "__main__":
    t1_noop_on_clean_env()
    t2_restore_from_swl_like_closure()
    t3_fallback_when_no_original_in_closure()
    t4_fallback_semantics()
    t5_init_calls_guard_first()
    print("ALL PASS")
