"""shutil_guard: 解除第三方启动器对全局 shutil.rmtree 的 IPC 劫持（防死锁）。

背景（2026-12-25 实测）：绘世启动器 (StableDiffusionWebUILauncher / swl) 启动 ComfyUI 时会通过
sitecustomize + 内置 zip 注入一层「enhanced_experience」补丁，把全局 ``shutil.rmtree`` 换成一个闭包：
它通过命名管道请求启动器进程代删文件，``readfull`` 没有超时。启动器端一旦不回包（并发删除/忙/弹窗），
任何调用 ``shutil.rmtree`` 的线程（包括 ``tempfile.TemporaryDirectory`` 退出时的清理）会永久阻塞。
CodecOPSD 的 gaze 线程（3 个并发）就是这样把整个 ComfyUI 卡死在 ``nodes.py:184 f.result()``。

本模块在自家插件加载时执行一次 ``install_guard()``：
- ``shutil.rmtree`` 是标准库原版 → 什么都不做；
- 被外部包装（闭包 wrapper）→ 从闭包里取回标准库原函数还原；取不到就用自带等价实现兜底。

Python 3.11 的 ``tempfile.TemporaryDirectory`` 清理是动态查找 ``shutil.rmtree``
（Lib/tempfile.py:890 ``_shutil.rmtree(name, onerror=onerror)``），所以还原全局函数后，
所有插件/库的 rmtree 与 TemporaryDirectory 都自动绕过那层 IPC，无需给每台机器单独打补丁。
"""

from __future__ import annotations

import logging
import os
import shutil
import stat
import sys

_LOG = logging.getLogger("P1_H3UpscaleBridge.shutil_guard")

_STDLIB_SHUTIL = os.path.normcase(os.path.abspath(shutil.__file__))


def _is_stdlib_rmtree(fn) -> bool:
    """True only for the real ``shutil.rmtree`` defined in the stdlib shutil.py."""
    code = getattr(fn, "__code__", None)
    if code is None:
        return False
    module = getattr(fn, "__module__", "") or ""
    if module != "shutil":
        return False
    filename = getattr(code, "co_filename", "") or ""
    if not filename:
        return False
    if filename.startswith("<"):  # e.g. "<enhanced_experience patches.shutil>" (synthetic code object)
        return False
    try:
        return os.path.normcase(os.path.abspath(filename)) == _STDLIB_SHUTIL
    except (OSError, ValueError):
        return False


def _original_from_closure(fn):
    """swl's patched_rmtree wraps the stdlib function in its closure: recover it if present."""
    cells = getattr(fn, "__closure__", None) or ()
    for cell in cells:
        try:
            value = cell.cell_contents
        except ValueError:  # empty cell
            continue
        if callable(value) and _is_stdlib_rmtree(value):
            return value
    return None


def _on_error(func, path, exc_info, ignore_errors, onerror):
    if ignore_errors:
        return
    if onerror is not None:
        onerror(func, path, exc_info)
        return
    raise exc_info[1]


def _unlink_tree(path, ignore_errors=False, onerror=None):
    """Fallback rmtree: same contract as stdlib rmtree (files, symlinks, nested dirs, read-only files)."""
    if isinstance(path, (bytes, bytearray)):
        path = os.fsdecode(path)
    path = os.fspath(path)

    def fail(func, p, exc_info):
        _on_error(func, p, exc_info, ignore_errors, onerror)

    try:
        st = os.lstat(path)
    except OSError:
        fail(os.lstat, path, sys.exc_info())
        return
    if not (stat.S_ISDIR(st.st_mode) and not stat.S_ISLNK(st.st_mode)):
        # Like stdlib: a plain file / symlink path is an error for rmtree
        fail(os.rmdir, path, (OSError, OSError(20, "Not a directory", path), None))
        return

    stack = [(path, False)]
    while stack:
        current, expanded = stack.pop()
        if expanded:
            try:
                os.rmdir(current)
            except OSError:
                fail(os.rmdir, current, sys.exc_info())
            continue
        try:
            with os.scandir(current) as it:
                entries = list(it)
        except FileNotFoundError:
            continue
        except OSError:
            fail(os.scandir, current, sys.exc_info())
            continue
        stack.append((current, True))
        for entry in entries:
            try:
                is_dir = entry.is_dir(follow_symlinks=False)
            except OSError:
                fail(os.scandir, entry.path, sys.exc_info())
                continue
            if is_dir:
                stack.append((entry.path, False))
            else:
                try:
                    os.unlink(entry.path)
                except OSError:
                    try:  # Windows read-only bit
                        os.chmod(entry.path, stat.S_IWRITE)
                        os.unlink(entry.path)
                    except OSError:
                        fail(os.unlink, entry.path, sys.exc_info())


def _safe_rmtree(path, ignore_errors=False, onerror=None, *, dir_fd=None):
    """Fallback matching Python 3.11 ``shutil.rmtree`` signature."""
    if dir_fd is not None:
        raise NotImplementedError("shutil_guard fallback rmtree does not support dir_fd")
    return _unlink_tree(path, ignore_errors=ignore_errors, onerror=onerror)


def install_guard() -> dict:
    """Restore the stdlib ``shutil.rmtree`` if a launcher / plugin wrapped it. Idempotent, cheap."""
    current = shutil.rmtree
    if _is_stdlib_rmtree(current):
        return {"action": "noop", "restored": False}
    wrapped_desc = "%s(%s)" % (
        getattr(current, "__module__", "") or "?",
        getattr(getattr(current, "__code__", None), "co_filename", "?"),
    )
    original = _original_from_closure(current)
    if original is not None:
        shutil.rmtree = original
        _LOG.warning(
            "P1 shutil guard: shutil.rmtree 被外部包装（%s），已从闭包还原为标准库原函数（防启动器 IPC 死锁）",
            wrapped_desc,
        )
        return {"action": "restored_from_closure", "restored": True, "wrapper": wrapped_desc}
    shutil.rmtree = _safe_rmtree
    _LOG.warning(
        "P1 shutil guard: shutil.rmtree 被外部包装（%s）且闭包里找不到原函数，已替换为自带安全实现（防启动器 IPC 死锁）",
        wrapped_desc,
    )
    return {"action": "replaced_with_fallback", "restored": True, "wrapper": wrapped_desc}
