"""P1_H3UpscaleBridge: 桥接 ethanfel 链引擎 ([207]) 与 NikoDemon80 链式二采 ([1680]/[1681])。

不修改两位原作者磁盘上的任何文件：
- 每段分配独立 2-clip 硬链接沙箱，彻底支持 0 / 5 / 22 / 39 / 56 及全部 17k+5 档位任意混排；
- 遇 cut(0) 或章节变分辨率自动归 clip_index=1（0 帧倒带）；
- 续接段硬链接上一段已批准候选的 2x 高清 latent（支持多候选审核、断点续跑、重抽，0 跳变）；
- 固定传 geiru_drop=0 中和 [1681] 面板残留的 geiru_drop_last='17'。
"""

import logging
import sys

from .shutil_guard import install_guard as _install_shutil_guard

# 最先执行：若启动器/第三方把全局 shutil.rmtree 换成了带 IPC 的包装（绘世启动器注入层），
# 立刻还原为标准库实现，防止 rmtree / TemporaryDirectory 清理在管道无回包时永久死锁。
_SHUTIL_GUARD = _install_shutil_guard()

from .bridge import (
    NODE_CLASS_MAPPINGS as _BRIDGE_NODES,
    NODE_DISPLAY_NAME_MAPPINGS as _BRIDGE_NAMES,
    extend_motion_context_pins,
)
from .whitebox_router import (
    NODE_CLASS_MAPPINGS as _ROUTER_NODES,
    NODE_DISPLAY_NAME_MAPPINGS as _ROUTER_NAMES,
)
from .chain_tail_drop import (
    NODE_CLASS_MAPPINGS as _TAILDROP_NODES,
    NODE_DISPLAY_NAME_MAPPINGS as _TAILDROP_NAMES,
)
from .chain_head_drop import (
    NODE_CLASS_MAPPINGS as _HEADDROP_NODES,
    NODE_DISPLAY_NAME_MAPPINGS as _HEADDROP_NAMES,
)
from .audio_seam_smooth import (
    NODE_CLASS_MAPPINGS as _AUDIOSEAM_NODES,
    NODE_DISPLAY_NAME_MAPPINGS as _AUDIOSEAM_NAMES,
)

NODE_CLASS_MAPPINGS = {**_BRIDGE_NODES, **_ROUTER_NODES, **_TAILDROP_NODES, **_HEADDROP_NODES, **_AUDIOSEAM_NODES}
NODE_DISPLAY_NAME_MAPPINGS = {**_BRIDGE_NAMES, **_ROUTER_NAMES, **_TAILDROP_NAMES, **_HEADDROP_NAMES, **_AUDIOSEAM_NAMES}

_LOG = logging.getLogger("P1_H3UpscaleBridge")

# 启动时尝试在内存中放行全套 17k+5 重叠档位（若 H3-Motion-Context 已加载）；
# 若尚未加载，bridge.py 执行时也会再次懒加载放行。
try:
    extend_motion_context_pins()
except Exception as _exc:
    _LOG.debug("P1_H3UpscaleBridge: deferred pin extension (%s)", _exc)

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
