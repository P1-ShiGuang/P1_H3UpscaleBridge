# P1_H3UpscaleBridge

轻量级单节点桥接插件，用于无缝打通 **ethanfel 链引擎**（`ComfyUI-MiniMaxH3-Contex-Loop`）与 **NikoDemon80 链式二采**（`ComfyUI-H3-Motion-Context`）。

## 解决的核心痛点
- **同机位续接（`masked_av 39` / `guide 22` / `5` / `56` / `90~243`）**：通过零占用的硬链接 2-clip 沙箱，让 `[1681] MiniMaxH3ChainUpscale` 精准锁死上一段 2x 高清尾帧再精修，**彻底消灭 63% 独立重绘造成的接缝跳变**。
- **真换场（`cut(0)`）与章节变分辨率**：自动重置为 `clip_index = 1`，**0 帧倒带、0 尺寸报错**。
- **任意混排**：`39 → 22 → 0 → 39 → 56` 任意组合永不报 `mixes pin lengths`。
- **多候选审核 & 断点续跑**：按 `run_name + 段号 + 批准 seed` 隔离沙箱，多候选反选不串帧。
- **零侵入**：不修改两位原作者插件的任何磁盘文件。

## 白模机位路由节点 `P1_WhiteboxRouter`（同包，2026-12-24 新增）

插在 `PlagueKindBundleOut.output_10`（原 `ref_video_0`）与 `MiniMaxH3ReferenceToVideo.ref_videos.ref_video_0` 之间：

- 输入：`clip_index` / `length`（均 forceInput，接子图 `[1799]` 同名输出；`clip_index` 为 **1-based**）、`mode`、`video_path`、`overlap_frames`、`max_frames_mode`、可选 `fallback_video`（接 `output_10`）
- 输出：`ref_video_0`（`IMAGE`，`[N,H,W,3]` float32 0..1）、`info`（`STRING` 日志）
- `mode`：
  - `multi_shot_folder`：扫描文件夹（`.mp4/.mov/.mkv/.webm`，自然排序），按 `clip_index`（1-based）取第 N 条；越界/空目录抛清晰 `ValueError`
  - `single_long_slice`：单条长白模切片，`start = (clip_index-1) * max(1, length - overlap_frames)`，PyAV seek 只解码当前段（seek 定位不准自动回退顺序解码）
  - `bypass`（或 `video_path` 留空）：透传 `fallback_video`
- `max_frames_mode`：`match_length`（截断 / 尾帧补齐到 `length`） / `keep_source`
- 单测：`tests/test_whitebox_router.py`（三模式 + 帧级切片一致 + 自然排序 + 越界报错 + 注册）

## 链引擎运输砍尾节点 `P1_ChainTailDrop`（同包，2026-12-25 新增）

插在 4 路流（images/audio/sampled_latent/upscaled_images）进入子图 `[1799]` 之前，实现**真·砍尾 17 帧**（零侵入链引擎）：

- 输入：`state`（接 `[1799].state`，同一条 plan 对象）、`sampled_latent`（`[1677]`）、`images`（`[219]`）、`audio`（`[220]`）、`tail_drop_frames`（默认 17，0..68）、`mode`（`auto_before_continuation`=仅非末段且下一段需续接时砍 / `all_except_last` / `always` / `off`）、可选 `upscaled_images`（`[1696]`，自动防双重砍尾）
- 输出：`sampled_latent` / `images` / `audio` / `upscaled_images`（接回 `[1799]` 同名口；`sampled_latent` 同时接 `[1680].latent`）、`actual_drop`（INT）、`info`（STRING）
- 三件同步事：① 四路流同裁（video latent 17 帧=5 步：T 27→22；audio latent 40Hz：150→122；PCM 32k：97333 样本）；② `state["plan"]` 本段 `raw_frames/delivered_frames/total_delivered_frames` 与后续段 `generation_start_frame/audio_start_seconds` 一起减 N；③ 防双重砍尾（1681 若已少 drop 帧就不再砍）
- `P1_WhiteboxRouter.single_long_slice` 新增 `tail_drop_frames`（默认 17）：步长 = `max(1, length - overlap_frames - tail_drop_frames)`
- 实测注意：`[1680].latent` 必须改吃砍尾后的 latent（否则 1681 超分沙箱里上一段仍是 raw，clip2 的头会被按旧尾帧重钉 → 接缝错位）；并且本机 `ComfyUI-H3-Motion-Context 0.8.0` 的 ChainUpscale 要求上一段 latent 步数 > 2×overlap（context 39 → >24 步），**90 帧段砍尾后 T=22 不满足**（报 `could not place clip 2 on the chain timeline`），**≥107 帧段（length≥124 砍 17 → T=32）可过**；同时勿把 `upscaled_images` 接进本节点（会与 1680→1681→1696 形成依赖环）。
- 单测：`tests/test_chain_tail_drop.py`（四路裁切/末段跳过/防双重/音频采样点/plan 账本/注册）。

## 启动器注入防护 `shutil_guard`（同包，2026-12-25 新增）

绘世启动器 (StableDiffusionWebUILauncher / swl) 启动 ComfyUI 时会注入 `sitecustomize`，把全局 `shutil.rmtree` 换成走命名管道请启动器代删的包装（`FileOperation.delete`，`readfull` 无超时）；启动器端不回包时任何 rmtree / `tempfile.TemporaryDirectory` 清理线程永久阻塞（实测 CodecOPSD 的 3 个 gaze 线程把它卡死在 `nodes.py:184 f.result()`，两次事故）。

- 本包 `__init__.py` 最先调用 `shutil_guard.install_guard()`：检测到 `shutil.rmtree` 被外部闭包包装 → 从闭包取回标准库原函数还原（取不到则用自带等价实现 `os.scandir/os.unlink/os.rmdir`，支持只读文件/onerror/ignore_errors，语义对齐 stdlib）；原版环境 noop。
- 因为 `tempfile.TemporaryDirectory` 清理是动态查 `shutil.rmtree`（3.11 `tempfile.py:890`），还原后**所有插件**的 rmtree/临时目录清理都自动绕过启动器 IPC，装本包即免疫，无需逐台打补丁。
- 单测：`tests/test_shutil_guard.py`（干净环境 noop；仿 swl 闭包 wrapper 还原后 rmtree/TemporaryDirectory 不走 wrapper；无原函数的合成 wrapper 走兜底实现并验 read-only 嵌套树/缺失路径报错/onerror；确认 `__init__.py` 先于其它导入执行）。

## 音频接缝平滑节点 `P1_AudioSeamSmooth`（同包，2026-12-31 新增）

专门解决链引擎在 `cut(0)` 硬切或跨场景拼接（`overlap=0` 导致音频上下文清零）时的环境声断层、低频轰鸣突变问题（零外部重依赖，纯 `torch + numpy`）：

- **位置**：接在 `#216 MiniMaxH3ChainAssemble`（或 `GetVideoComponents`）输出 `AUDIO` 之后，再送进最终视频合成。
- **核心参数**：
  - `mode`：`auto_from_state`（自动读取 `state["plan"]` 里所有 `cut(0)` 切点秒数）/ `manual_times`（逗号手动填秒数）/ `auto_detect`（自动检测 `≥6.5 dB` 响度突变）/ `off`（透传）
  - `level_scenes`：跨切点平滑响度对齐（默认 `True`，保留人声动态不抽吸）
  - `sub_bass_smooth`：切点 `<140 Hz` 低频轰鸣平滑压制（默认 `0.30`）
  - `seam_ms`：切点微羽化窗口（默认 `140 ms`，无倒放卡顿）
  - `transition_sfx_gain`：可选切点柔和低频气浪过渡（默认 `0.0` 关闭；建议 `0.25~0.35`）
  - 可选 `bgm_audio` + `bgm_volume_db`（默认 `-16 dB`）：外挂连续背景音乐/环境底噪，自动重采样/循环裁切并在人声段平滑闪避。
- 单测：`tests/test_audio_seam_smooth.py`（注册 / state 解析 / 响度跃变收敛 / 自动检测 + BGM 混音 + Whoosh / off 透传）。

## 接线方式
将 `P1 H3 链引擎二采桥接 (207↔1681)` 放在子图 `[1799]` 和 `[1680] SaveLatent` 之间：
- 输入：`state` ← `[1799].state`，`noise_seed` ← `[1799].noise_seed`
- 输出：`filename_prefix` / `clip_index` / `pin_frames` / `geiru_drop` → 分别连到 `[1680] SaveLatent` 同名输入口
- `[1681] ChainUpscale` 保持 `follow_save_latent = True` 且 `latent_path` 连自 `[1680]`。
