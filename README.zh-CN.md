<h1 align="center">☕ Coffee-Infra</h1>

<p align="center"><b>一杯咖啡的token成本，把你的推理系统最高提速 700×。</b></p>
<p align="center"><sub>你的私人基础设施工程师 —— 任意模型 × 任意设备 × 任意推理框架</sub></p>

<p align="center">
  <a href="README.md">English</a> · <b>简体中文</b>
</p>

<p align="center">📌 <b>这只是一个有趣的开源工具，不是论文，也与任何会议 / 期刊投稿无关。</b></p>

<p align="center">
  <a href="#进化结果">结果</a> ·
  <a href="#运行方式全部交给-agent">运行方式</a> ·
  <a href="#构建你自己的加速示例">构建自己的示例</a> ·
  <a href="#文档">文档</a>
</p>

**Coffee-Infra** 是一个**基于 Claude Code 的 harness**，用于系统性地加速任意模型 × 框架 × 设备上的推理 —— vLLM、llama.cpp、diffusers、MLX，或自定义包。廉价的 LLM agent 在代际进化循环中迭代，唯一的评分标准是**实测的端到端 wall-clock 加速比**：主线要求无损（输出完全一致），或在质量预算内允许有损。

我们不追逐 kernel 级的局部优化 —— 局部提速放回完整系统后往往会消失（瓶颈不在这里，或者被 dispatch / 同步 / 内存布局的开销吃掉）。我们做的是**系统级、测量驱动的特化**：先测清楚这台机器、这个模型、这份负载真正把时间花在哪里，然后只攻击关键路径。

## 进化结果

分为机器人和其他两类；每个「模型 × 设备 × 平台」一行。**无损（Lossless）** = 严格契约下的最佳结果；**有损（Lossy）** = 质量预算内的最佳结果。每个加速比单元格上方是主数字，下方是实测的原始版本 → 冠军版本变化（LLM：decode tok/s；内容生成：单次生成耗时；机器人：单个 action chunk 耗时）。加速比是所有计分 shape 的几何平均；≈ 表示推算值。

> 📌 **注**：轨迹链接需要脱敏后才能公开。

| <sub>层级</sub> | <sub>不变量</sub> | <sub>含义</sub> |
|---|---|---|
| <sub>tier-1</sub> | <sub>原始输出（logits）</sub> | <sub>在 1e-4 容差内逐位一致；先测量引擎自身的噪声水平</sub> |
| <sub>tier-2</sub> | <sub>交付产物（**无损主线**）</sub> | <sub>token ID / 像素 / action 字节完全一致；底层计算方式可自由改动</sub> |
| <sub>tier-3</sub> | <sub>质量预算（**有损**）</sub> | <sub>输出允许变化，但成功率 / 准确率 / 感知指标需保持在预算内</sub> |

**🤖 机器人（Robotics）**

| 模型 | 设备 / 平台 | Tier-2：无损 | Tier-3：有损 | 后端模型 | 轨迹 |
|---|:---:|---|---|:---:|:---:|
| **LingBot-VA**<br><sub>视频-动作世界模型</sub> | GB200 | **8.77×**<br><sub>action chunk ≈8.6 s → ≈1.0 s</sub> | **722.76×**<br><sub>action chunk 12.5 s → 17 ms</sub> | Qwen-Flash-Next | [link][drive] |
| | | | **400.58×**<br><sub>action chunk 12.5 s → 31 ms</sub> | DeepSeek-Flash | [link][drive] |
| | | | **400.6×**<br><sub>action chunk 12.5 s → 31 ms</sub> | Qwen4-Max | [link][drive] |
| **FastWAM**<br><sub>世界-动作模型</sub> | GB200 | **2.57×**<br><sub>action chunk ≈18 ms → ≈7.0 ms</sub> | **6.75×**<br><sub>action chunk ≈18 ms → ≈2.7 ms</sub> | Qwen4-Max | [link][drive] |
|  | RTX 4090 | **3.99×** | — | DeepSeek-Flash | [link][drive] |
| **Pi0.5**<br><sub>机器人策略</sub> | Jetson | **4.2×** | — | DeepSeek-Flash | [link][drive] |
|   | RTX 4090 | **5.7×** | — | DeepSeek-Flash | [link][drive] |
| **Small policy model**<br><sub>机器人策略</sub> | RTX 4090 | **≈6×** | — | DeepSeek-Flash | [link][drive] |

**💬 LLM 与内容生成**

| 模型 | 设备 / 平台 | Tier-2：无损 | Tier-3：有损 | 后端模型 | 轨迹 |
|---|:---:|---|---|:---:|:---:|
| **Qwen4-35A3B**<br><sub>MoE LLM · TBD</sub> | 国产 NPU (AX8860P)<br><sub>SgLang</sub> | **6.5×**<br><sub>decode 20 → 130 tok/s<br>prefiling 120 → 4k tok/s</sub> | — | DeepSeek-Flash | [link][drive] |
| **Qwen2.5-0.5B**<br><sub>稠密 LLM</sub> | ARM CPU<br><sub>NVIDIA Grace · 1 线程 · llama.cpp</sub> | **3.05×**<br><sub>4.6 → 16.0 tok/s, b1</sub> | **4.45×**<br><sub>2.7 → 12.3 tok/s, b1</sub> | GLM-5.3 | [link][drive] |
| **Ling-Tiny-3**<br><sub>8B-MoE LLM</sub> | MacBook Air M5<br><sub>Metal + MLX</sub> |  — | **3×**<br><sub>50 → 160 tok/s</sub> | DeepSeek-Flash | [link][drive] |
| **Qwen3.8-Flash-Next**<br><sub>NVFP4 LLM</sub> | GB200<br><sub>vLLM 0.32</sub> | **1.13×**<br><sub>16k decode ≈343 → 397 tok/s<br>4k prefill ≈8.5k → 10.2k tok/s</sub> | — | Opus-5 | [link][drive] |
| **MiniMax-H3**<br><sub>视频 + 音频</sub> | GB200<br><sub>vLLM-Omni + FastH3-VSA</sub> | — | **22.2×**<br><sub>相对原始版本<br>1344×768 12s 视频：566 s → 25.5 s</sub> | Qwen4-Max | [link][drive] |
| **Qwen-Image-2.1**<br><sub>文生图</sub> | GB200<br><sub>diffusers</sub> | — | **3.04×**<br><sub>1024² 20 步出图：1.67 s → 0.44 s</sub> | Opus-5 | [link][drive] |

[drive]: https://drive.google.com/drive/folders/1oYRFV0WONAfEUtOZHLIWRlcudiqKwVj7?usp=sharing

---


<p align="center">
  <a href="报告/Bayesian-RSI-推理系统加速.html"><img src="assets/ladder-lingbot.svg" width="49%" alt="LingBot-VA：49 代进化到 400.6×"/></a>
  <a href="报告/Bayesian-RSI-推理系统加速.html"><img src="assets/ladder-fastwam.svg" width="49%" alt="FastWAM：无损 16 代 + 质量 40 代进化到 6.75×"/></a>
</p>
<p align="center">
  <a href="报告/Bayesian-RSI-推理系统加速.html"><img src="assets/ladder-arm-cpu.svg" width="49%" alt="ARM-CPU decode：无损 tier-1，再经 easy gate 4.45× / MATH gate 2.47×"/></a>
  <a href="报告/Bayesian-RSI-推理系统加速.html"><img src="assets/ladder-qwen-image.svg" width="49%" alt="Qwen-Image：50 代进化，在 LPIPS+CLIP 门槛下达到 3.04×"/></a>
</p>

## 运行方式（全部交给 Agent）

安装一个带 shell 权限的 agent（推荐 Claude Code），按顺序粘贴下面的提示词。

> **套餐与模型建议**：推荐阿里云百炼 Agent 套餐（个人 Pro）；智谱可选；预算充足可用 Claude / OpenAI；不建议豆包套餐（稳定性较差）。搭建环境用 max 档模型、最高推理强度（如 Qwen4-max，xhigh/max）；进化子会话用便宜的模型（如 DeepSeek-Flash，max 强度）。

### ① 框架环境

所有任务共用：Python ≥3.11、git、uv、Claude CLI、框架 venv。安装线索见 [`SETUP.md`](SETUP.md)。

> `<仓库路径>` 里有一个 RSI 系统。先看看它是什么。然后按照 SETUP.md 里的线索，
> 把本机环境配置好，让系统能正常运行。注意：原系统装在 GB200 机器上，
> 你可能需要针对这台机器做一些适配。

### ② 示例环境（并开始进化）

每个任务按 `examples/<case>/ENV.md` 重建自己的引擎环境：引擎（vLLM / diffusers / 自定义包）和权重都太大且依赖特定硬件，无法随仓库分发；而进化需要**热修改** —— **Python overlay**（import 时遮蔽）加 **CUDA kernel**（针对本机架构用 nvcc 编译，通过 ctypes 加载）—— 这样 agent 的改动才能在运行中的引擎里生效。通用操作手册：[`examples/ENGINE_ENV.md`](examples/ENGINE_ENV.md)。

> 这是 `<任务，例如 LingBot-VA>` 任务。按照 `examples/<case>/ENV.md` 里的线索，
> 在本机 `<GPU 型号>` 上搭好 `<模型>` 的加速示例。注意：原系统装在 GB200 上，
> 部分记录的耗时可能与本机结果不同。恢复出一个 RSI 系统能修改 CUDA kernel
> + Python overlay 的示例。搭好后开始进化：总共 20 代，每代 5 个 plan、
> 2 个实现，关闭所有 early stopping，契约设为 token-exact。使用
> `<xxx_deepseek.json>` —— 注意：只有子会话用这个模型（本地后端 LLM 替换），
> 外层会话的模型配置不要动。

进化开始前，agent 必须通过**验收门**：`driver --check` 用原始引擎对自身评分，结果必须约为 1.00×（不消耗 token）。运行过程中：`tail -f <run_dir>/status.txt`；停止 = 中断；恢复 = 重新运行同一个 `--run-dir`；用 `examples/extract_champion.py` 提取冠军。

## 构建你自己的加速示例

一个示例由五部分组成（可复制 [`examples/lingbot_va/`](examples/lingbot_va/) 或 [`examples/fastwam/`](examples/fastwam/)）：

1. **`seed/`** —— 起始 git 仓库：overlay 查找器 + 空的 `overlay/`（Python/Triton）+ `kernels/`（CUDA/C++）+ `bench.py` 本地 A/B 对比工具；
2. **`grader/`** —— 私有评分器：随机 prompt 抽样、token 级质量门、A-B-A 配对计时、几何平均加速比（对 agent 不可见）；
3. **`taskdata/`** —— 私有 prompt 池 + 冻结的原始版本参考摘要（`make_refdata.py`）；
4. **`task.yaml`** —— 契约（`equivalence: token_exact`）、计分 / 超规格 shape、评分器参数、审计与看门狗、哨兵、子会话模型配置；
5. **`ENV.md` + 锁文件** —— 环境说明卡，任何人（或任何 agent）都能在任意机器上重建。

**如何选择契约**：`token_exact` 门槛最高、评分成本最低（sha256 比较），建议从这里开始；`quality_budget` 需要真实的质量指标（LIBERO 成功率、benchmark 准确率……），评分成本更高，但能解锁大的优化杠杆 —— 减步数 / 量化 / 缓存（上面那个 400×）。让任务数据和评分用例在输入/输出长度上保持多样：既能防止过拟合，也能检验质量门是否真的守得住。

> 我想在 `<设备>` 上无损加速 `<模型>`，运行在 `<推理框架/引擎>` 上。参照
> `examples/lingbot_va/`，构建 `examples/<my_case>/`：搭好引擎环境并写好 ENV.md；
> 在 seed/ 中构建两种热修改面（Python overlay + CUDA kernel；它们未覆盖的 shape
> 必须回退到原始路径）；编写私有评分器（随机 prompt、token-exact 质量门、A-B-A 配对计时）；
> 用 make_refdata.py 冻结原始参考；写 task.yaml（token_exact 契约、超规格 shape、
> 审计）。验收标准：`driver --check` 读数约为 1.00×。然后进化：20 代，
> 每代 5 个 plan + 2 个实现，关闭 early stopping，子会话使用 `<settings.json>`。

## 文档

| 文档 | 内容 |
|---|---|
| [`SETUP.md`](SETUP.md) | 框架环境搭建（面向 agent 编写） |
| [`examples/ENGINE_ENV.md`](examples/ENGINE_ENV.md) | 通用引擎环境操作手册 + 踩坑目录 |
| `examples/<case>/ENV.md` / `README.md` | 各任务的环境说明卡 / 负载与契约 |
