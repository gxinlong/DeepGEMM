# SM90 W4A8 Mega MoE 优化交接

更新时间：2026-12-11（Asia/Shanghai）。本次交接已实时核验远端 Git、文件哈希、包路径和启动脚本；性能与正确性数字来自已保存实验，本次没有重新跑 GPU 测试。

## 0. 接手先读

1. **优化已暂停，是用户要求的停止状态。** 当前请求只要求提交与交接；不要自动继续长时间实验、安装包或重启 decode 服务。后续用户明确要求继续时再恢复。
2. 有效代码已在 DeepGEMM 独立 worktree 的 `codex/sm90-int4-b48-throughput` 分支提交。最后 kernel commit 是 `4e4b9621d408a14e853e8da24d2f1dacda845fe3`，此前最新文档 commit 是 `bcfd70af4d9bbd3947289b062b32aaaa5be49e19`。本交接提交继续位于同一分支，**不是主 checkout 的 `dev`**。
3. **80% 稳定 DRAM 利用率 / B8 完整调用 116.25 μs 的目标没有达到。** 当前未插桩 seed101 结果：B4 86.321 μs，B8 124.131 μs；单个 NCU 样本超过 80% 不能宣称达标。
4. 本轮优化只保留在独立分支；没有把新 kernel 安装到全局环境，也没有更新 decode 服务。SGLang 的早期 W4A8 Mega MoE 接入已另行提交。
5. 全局 `sgl-deep-gemm` editable 仍指向主 checkout 的 `build/editable`。**测试当前优化版，必须显式设置 `PYTHONPATH=$WT/build/editable` 并从 `/tmp` 启动。** 不要把“导入成功”当成加载了优化版。
6. 正确性存在已知限定：扩展 checkpoint ramp 在 uneven B4/B8 的 rank3 超过原 FP32 容差；generic hot B17 存在非逐位重复。它们在父版本也存在，但没有修复，不得写成“全部精度测试通过”。
7. 后文简称：**B4/B8 = 每 rank decode token 数 4/8**；L1/L2 = MoE 的第一/第二个 GEMM，不是缓存层级；N8 = swap/register-operand 路径的 token bucket，不等于全局 B8。

推荐阅读顺序：本文件 → [当前结果与限定](README.md) → [历史快照说明](handoff/README.md) → 对应历史记录与原始 `runs/`。

## 1. 仓库、分支和文件位置

### 1.1 远端主路径

| 项目 | 位置 / 状态 |
|---|---|
| 开发机器 | `ssh slime_dev1` |
| 用户 fork | `https://github.com/gxinlong/DeepGEMM.git`，remote `origin` |
| 上游 fork | `https://github.com/sgl-project/DeepGEMM.git`，remote `sgl-project` |
| DeepGEMM 主 checkout | `/gxl-workspace/github/sgl-project/DeepGEMM`，分支 `dev`，HEAD `cc0f53ee5e7dd8219a26cb018ef4ecd7708ba681` |
| 本轮实验根目录 EXP | `/gxl-workspace/github/sgl-project/DeepGEMM/experiments/sm90_int4_b48_20261210` |
| 有效优化 worktree WT | `$EXP/retained`，分支 `codex/sm90-int4-b48-throughput` |
| 可导入的当前包 | `$WT/build/editable/deep_gemm` |
| 实验包别名 | `$EXP/retained_staged` → `$WT/build/editable` |
| 原始 NCU 报告 | 主 checkout 下的 `profile/int4-b48-*`，**不是** `$EXP/profile` |
| SGLang checkout | `/gxl-workspace/sglang`，分支 `codex/sm90-int4-mega-moe`，HEAD `3db539e1b1e6de02e51098b9e7fcfa0754f7d4d9` |
| SGLang remotes | `origin=https://github.com/gxinlong/sglang.git`；`upstream=https://github.com/sgl-project/sglang.git` |

本次检查：WT 原先干净；主 checkout 仅有未跟踪 `experiments/`、`profile/`；SGLang 有未跟踪 `agent_space/`、`aim_infer`、`cute_mma_demo/`。这些不属于本次提交，不能批量 `git add .`。本次只向 WT 提交交接材料，没有 push 或切换主 checkout。

### 1.2 本地证据镜像

主要镜像：

```text
/Users/gaoxinlong/workspace/github/kda/profile/megamoe-int4-b48-20261210
```

较早的镜像：

```text
/Users/gaoxinlong/workspace/github/DeepGEMM/experiments/sm90_int4_mega_moe/b48_20261210
```

主镜像包含 `REPORT.md`、`docs/`、`analysis/`、`harness/`、`runs/`、`retained_source/`、`retained_tests/`、以及映射后的 `profile/` NCU 目录。`retained_source` 是代码快照，不是 Git worktree，不能在那里改完就以为已改到实际 JIT 输入。某些 Python 文件不在该快照中，以远端 WT 的源码为准。

### 1.3 代码阅读入口（相对于 DeepGEMM repo）

| 文件 | 职责 |
|---|---|
| `deep_gemm/mega/int4.py` | checkpoint packing 解析、scale 检查、INT4 权重准备与 opaque tile 编码 |
| `deep_gemm/include/deep_gemm/common/sm90_int4_decode.cuh` | INT4→FP8 fragment 转换、MAD/offset 路径、LDSM 映射 |
| `deep_gemm/include/deep_gemm/impls/sm90_fp8_fp4_mega_moe.cuh` | Mega kernel：dispatch、TMA、WGMMA、scale、完成协议、combine |
| `deep_gemm/include/deep_gemm/scheduler/sm90_fp8_fp4_mega_moe.cuh` | 专家计数复用与 tile 分配 |
| `csrc/jit_kernels/impls/sm90_fp8_fp4_mega_moe.hpp` | host specialization、tile/stage 配置、TMA descriptor 和 JIT 模板 |
| `csrc/apis/sm90_fp8_fp4_mega.hpp`、`csrc/torch_library_api.cpp` | native API / Torch 注册 |
| `sgl_deep_gemm/__init__.py` | SGL 发行版 public loader，editable 包需要使用这个 initializer |
| `develop_sgl_deep_gemm.sh` | native 构建、Python/JIT 符号链接 staging、editable 安装 |
| `tests/experimental/sm90_int4_b48/` | 已入 Git 的独立正确性、持续吞吐与 generation stress |
| `sgl_deep_gemm/tests/` | 初始 INT4 权重/集成/通用 EP8 测试 |

SGLang 主要改动：`python/sglang/srt/layers/moe/mega_moe_sm90.py`、`mega_moe.py`、`layers/quantization/w4afp8.py`、`layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a8_fp8_moe.py`，以及 `models/qwen2_moe.py`。

## 2. 已提交的 commit 链

以下 DeepGEMM commit 按时间顺序，完整 SHA/修改路径见 [实时状态快照](handoff/live_state.json)。它们线性继承上游 `cc0f53ee`，不应只 cherry-pick 最后一个 LDSM commit 到上游后就期望获得完整 W4A8 能力。

| Commit | 内容 |
|---|---|
| `cc0f53ee5e7dd8219a26cb018ef4ecd7708ba681` | 上游 dev 基点：SM90 FP8/MXFP4 Mega MoE |
| `eff4594490fd1fc8b1c5f32a72c12128bdd7a795` | SM90 signed INT4×FP8 Mega MoE、权重准备、API、editable 脚本、初始测试 |
| `94bc0b51f60b7691aa68172bb92d4592e5167794` | 合法零 group scale 与原生 W4AFP8 接入测试 |
| `dade60a730920fa7e41cdadc2e0effbb378759aa` | packed MAD121 decoder；本轮 B4/B8 优化基线 |
| `c643a1173a765814befc2b5762ba5430c9900ae4` | 小 decode 路径：有效行搬运、scale 预取、stage 释放、cache/metadata 等组合优化；正式测试入口 |
| `dafd8e4ce72d56eeccff6b5a7b40c5de89ac340c` | q+8 + Tensor Core 去偏、修复密集 fallback 性能、B4 紧凑六级流水 |
| `c406966e8168981ec8a3fc471836d4082112b99e` | grid-wide 512B combine 切片归属 |
| `e902d3d9b7069c22c91b4aa50366c60f1676d81d` | CTA0 直接计数发布、last-CTA rank completion |
| `90d1c9b3c4930b4f97f328f7d7cf6d36a2463304` | CTA 内缓存并复用 64 个 local expert 的 receive-count sums |
| `28210323fd4deb269ea5d8346509773a9644d110` | 仅 B4 第一层 GEMM 动态领取 tile |
| `4e4b9621d408a14e853e8da24d2f1dacda845fe3` | 仅 bounded N8 用 matrix loads；当前最后 kernel commit |
| `bcfd70af4d9bbd3947289b062b32aaaa5be49e19` | 文档限定：capture-order 偏差、后续无收益实验、最新结果 |
| 本交接提交 | `HANDOFF.md`、历史/测量/提交索引、README 入口；用下方命令取得本提交 SHA |

```bash
git -C "$WT" log -1 --format='%H %s' -- tests/experimental/sm90_int4_b48/HANDOFF.md
git -C "$WT" log --reverse --oneline cc0f53ee..HEAD
git -C "$WT" diff --stat cc0f53ee..HEAD
```

SGLang 已提交：

| Commit | 内容 |
|---|---|
| `ff33a40f84b9e88eb2300fc36b2fe9e2b8b5f054` | compressed-tensors W4AFP8 → SM90 INT4 Mega MoE 接入 |
| `3db539e1b1e6de02e51098b9e7fcfa0754f7d4d9` | 原生 `w4afp8` checkpoint 加载和权重准备接入 |

本次交接没有新增算法改动，也没有合并或推送上述分支。后续迁移优先使用完整分支/新 worktree；若要 rebase 到更新上游，应先重验 native/JIT、数值与吞吐，不能把这里的性能数字直接沿用。

## 3. 工作负载、数值和比较合同

- 模型形状：Qwen3.5-397B-A17B routed experts；H=4096、I=1024、E=512、top-k=10、EP=8，每卡 64 个专家。共享专家不属于本 timed routed MoE。
- L1 权重逻辑形状 `[64, 2048, 4096]`，L2 `[64, 4096, 1024]`。HBM 保留 packed INT4；FP32 weight scale 为每输出通道、每 K128 group。
- BF16 输入 staging/输出；动态 per-token K128 FP8 激活；SwiGLU 之后的内部量化仍为 K128。不能用改变成 K64 的候选宣称在同一算法上提速。
- `packing='compressed-tensors'` 是 int32 中八个 offset-coded nibble；`packing='signed'` 是 int8/uint8 中两个二补码 nibble、低 nibble 在前。两者在准备阶段统一到内部格式。
- scale 允许有限非负值，包含零；不是 MXFP4。prepared weights 是 opaque tile，必须与对应 decoder、scale×512 等约定配套。
- 容量与实际 token bound 分开：本轮性能基线使用 `--capacity 16`，实际 tokens 为 4/8。最初 capacity8 对照曾精度失败，不能复用它的时间。
- 所有 rank 必须参与 collective；空 rank 也启动，`num_tokens_bound` 必须覆盖所有 rank 且各 rank 一致。
- 小 decode specialization 针对上述 EP8 Qwen 形状和 global per-rank bound 4/8；其他形状/边界继续走通用分支。不能把仅 B4 的动态调度/六级布局描述成所有 batch 通用。

**算子 DeepEP 基线**：相同 INT4 整数在计时前精确展开成 FP8，保留相同数值，包含 DeepEP dispatch、两个 masked FP8 DeepGEMM、SwiGLU/quant、DeepEP combine。为了满足 masked FP8 GEMM，scale 在 N128 内共享。其 HBM 权重是 1B/weight，Mega 是 0.5B/weight。完整 Mega Graph 包含 pre-dispatch + Mega。权重准备/展开、router、shared expert、其他模型层均不计时。

所以最终约 2.5× 比较同时包含通信/计算融合和权重存储字节差异，不是两个 native packed-INT4 实现的纯 kernel 对照。任意 per-channel scale 由独立 FP32 reference 测试覆盖。DeepEP 相对 L2 阈值 `<0.03`，独立 FP32 reference 阈值 `<0.015`；不能混用阈值。

## 4. 当前结果与目标差距

### 4.1 持续吞吐（未插桩）

基线证据：`$EXP/runs/baseline_c/result.json`；当前证据：`$EXP/runs/n8_phase_retained_control/result.json`。本交接也归档了这两份原始 JSON。

| tokens/rank | 初始 Mega Event / wall μs | 当前 Mega Event / wall μs | 当前同轮 DeepEP+DeepGEMM Event / wall μs | Mega 累计降时 | 当前相对 DeepEP 加速 |
|---:|---:|---:|---:|---:|---:|
| 4 | 112.8365 / 113.0973 | 86.3206 / 86.5484 | 221.7587 / 221.9841 | 23.50% | 2.569× |
| 8 | 155.8947 / 156.1690 | 124.1312 / 124.4401 | 309.5635 / 309.9157 | 20.37% | 2.494× |

初始→最终是历史同形状、同 seed/route/capacity/protocol 的端点，不是本次交接重新做的相邻 A/B。各阶段局部增益不可简单相加。B8 离 116.25 μs 仍差约 7.88 μs。旧对话中的 1.8× 属于更早测试，当前这组基线起点约 1.98×；严格地说 1.8× 再降时 20% 是 2.25×，不是 2.5×。

当前同轮 DeepEP relative L2：B4 `0.0152190942`，B8 `0.0160128176`，低于其 0.03 阈值。这不能替代下面的独立 FP32 gate。

### 4.2 MBU / NCU 不同口径

- 每 active expert：packed weight `6,291,456 B` + FP32 scale `393,216 B` = `6,684,672 B`。
- seed101 平均 active experts/rank：B4 `29.125`、B8 `45.875`；rank4 则为 34/53。
- logical useful MBU = 平均 active experts × 6,684,672 /（最慢 rank 完整 Event 秒数 × 3.35e12）。当前 B4 约 **67.33%**，B8 约 **73.74%**。
- NCU rank4 三个 B8 主 kernel DRAM 利用率为 **79.215 / 79.439 / 80.132%**，均值约 **79.595%**；对应时间 **126.144 / 125.760 / 124.608 μs**，read 约 334.47–334.65 MB。
- NCU B4 为 **71.439 / 72.539 / 73.282%**，时间 **89.440 / 88.096 / 87.104 μs**。
- NCU 是 profiled rank 的硬件 DRAM 计数；logical MBU 是平均有效字节除以完整调用时间，scale 可能命中缓存，rank 负载也不同。两个数不能互换。
- 对这个实际 random route，116.25 μs 对应约 **78.74% logical weight+scale MBU**，不是严格的 80%；仍保留用户给定的 116.25 μs latency target。
- 机器实时 NVML 名称为 **NVIDIA L20Y**（8 卡、SM90 实验代码、历史 132 SM），不能把 H800 品牌当作已验证。3.35 TB/s 是本任务约定的归一化峰值。当前 driver `570.148.08`，每卡 NVML 显存 `81559 MiB`。

### 4.3 N8 增量测量限定

后续 A/A 发现：独立 capture 的两个相同 Graph 存在约 0.3–0.4 μs 差异，反转 capture 顺序会翻转符号；同一个 Graph 的 alias 对照接近零。第 2–100 次 replay 也有差异，不能只丢掉第一次或人为扣估计偏差。

balanced two-Graph 正/反 capture 的 N8 A/B delta：B4 seed101 `-0.755/+0.025 μs`、seed202 `-0.718/+0.061`；B8 seed101 `-0.109/-0.156`、seed202 `-1.874/-0.993`。因此不能把原来不足 1 μs 的改善写成普遍固定收益。hot B8 另有约 0.45 μs 回退记录，保留在案。

证据：`analysis/ldmatrix_timing_controls.json`、`docs/ldmatrix_stage_interaction.md`、screens170–172。有效源代码仍保留 4e4b962；这是带明确限定的本地 checkpoint。

## 5. 最终保留的优化：发现、机制、范围、证据

### 5.1 量化编码与 Tensor Core 协同

NCU/SASS 观察提示整数解码指令开销，Tensor Core 尚有余量。q+8 准备把 `q∈[-8,7]` 变成 `u∈[0,15]`；E4M3 byte0..15 表示 u/512。以常量负偏置 WGMMA 实现 `Σ(q+8)a - 8Σa`，prepared scale 相应乘 512。小 M 路径生成寄存器 operand，不在 HBM 中展开 FP8 权重。

其他几何仍可用 signed MAD121 解码；MAD 所需 nibble 编码必须与准备函数匹配。q+8 的 dense shared-operand fallback 曾明显变慢，最终以显式 PRMT、masked XOR 和 byte-safe addition 恢复。`__byte_perm` 会丢弃 PRMT 的 sign-replication selector 位，历史错误版本不能复用。

早期 offset 单独对照完整调用改善约 1%–1.6%，浮点求和路径变化，不能要求与父版本逐位一致。证据：`docs/baseline_notes.md` offset sections、`analysis/patches/offset_scoped_xoradd.patch`、commit dafd8e4。

### 5.2 有效行数据搬运与稀疏/热点自适应布局

对比有效权重字节与实际 read 流量，发现小专家仍搬满 64 行。保留四行对齐的 A/SFA 搬运与 L1 输出切片，TMA descriptor、对齐和 expected transaction bytes 同步修改。A8 初版 SFA 目的地址未对齐，hot route 曾失败；不能只改 copy size。

B4 按真实 local expert 最大接收量判断：最大≤8 用紧凑 A 布局和六级流水，否则四级完整布局。B8 保留四级。每 rank token 少不代表每 expert token 少；需要跨 rank 计数以及所有参与 warp 对布局的统一 acquire。必须验证同 Graph random→hot→random。

早期 A8v2 单独 B8 约155.65→150.89 μs；offset 父版本上的 B4 六级对照约92.62/92.74→91.68/91.78 μs。这些是分阶段证据，不是当前独立 ablation。证据：`docs/baseline_notes.md`、commit c643a11/dafd8e4。

### 5.3 消费者/生产者依赖顺序与缓存

WGMMA outstanding 时从 shared 预取 scale 并计算缩放系数；当前 WGMMA 完成、promotion 和 fragment lifetime 条件满足后释放 stage，再等待下一 stage full。这样 loader 能提前复用空槽。不是无条件删 barrier/fence，也不是已证明的指令 co-issue。

packed B 使用 EVICT_FIRST，scale 保留正常策略；L2 persistent scale slab 没有保留。后续更深 B ring、多 outstanding WGMMA、直接 global scale 等不能稳定提升，说明“有 wait”不等于“加 stage 就能消掉 wait”。

### 5.4 工作分配、元数据与完成协议

- **grid-wide combine**：原来切片已存在，但仅 token owner CTA 内分配；现在 512B `(token,hidden_slice)` 分散全 grid，B8 128 个任务落到 128 CTA。保持原有有序 FP32 top-k 求和、cast、TMA store/drain 和 all-rank barrier。三个 seed 的完整 B8 增量约1.8–2.2 μs；正式相邻对照也有较小的正收益。commit c406966，`docs/grid_combine.md`。
- **CTA0 直接计数发布 + last-CTA completion**：复用 source-slot counters，取消重复 histogram pass；CTA acquire/release RMW 链汇集 scatter 可见性，最后 CTA 发布 rank 完成。保留 NVLink alternating generation、system acquire、CTA joins 和 cleanup。正式 B8 127.033→125.056 μs；这是两个改动组合的测量。commit e902d3d9，`docs/last_arrival_plan.md`、`docs/head_barrier_screens.md`。
- **CTA 内 receive-count cache**：64 个 local expert 的 8-rank sums 计算一次，复用空闲的 512B generic SF scratch，64 count + ready word 共260B。没有新增全局存储。不同角色复用 shared counts。独立进程 B8 对照曾符号不一致，保留依据是实际 SASS 一致的重复同进程配对；不能隐去混合结果。commit90d1c9b3，`docs/shared_recv_counts.md`。
- **B4 动态 L1 ticket**：空闲 CTA 继续领第一 GEMM tile，减少静态分配尾部；原子领取也有成本。B4 两个 random seed 和 hot 有收益，seed202 中性；B8 mixed/regressing，因此只保留 B4。commit28210323，`docs/dynamic_l1.md`。

### 5.5 N8 shared→register matrix loads

推导 packed INT4 tile 的 lane/address/register 映射，4 条 `ldmatrix.m8n8.x4.shared.b16` 替代16条标量 shared loads。B4 六级按 K32 grouping，B8 四级按 row grouping；N16/N32 和 dense fallback 保留 scalar/source 路径。64 个 mapping case、8卡共393,216 words 检查覆盖及精确位映射。它减少加载/地址指令，不减少权重字节。

整个函数 codegen 也会影响未改源码的 fallback，所以全 bucket 版本 hot regression 后缩到 N8；最终收益仍受第4.3节的测量限定。commit4e4b962，`docs/int4_ldmatrix.md`、`docs/ldmatrix_stage_interaction.md`。

## 6. 历史探索地图：哪些不要盲目重复

全量索引保留 **241 个 candidate、41 个 native build 条目、947 条测量记录**。candidate 数不是成功优化数；包含编译失败、数值失败、诊断、无效测量和基线。见 `handoff/manifest.json`、`handoff/measurements.json`、`handoff/experiment_index.json` 和54份历史文档快照。

| 方向 / 代表 candidate | 结论与原因 | 原始 EXP 下入口 |
|---|---|---|
| MAD121、q+8、signed fallback | 保留匹配格式的实现；PRMT intrinsic 错误版失败 | `docs/baseline_notes.md` |
| A8/A4、L1 output slices、SFA trim | 保留占用行路径；A8 初版 SFA misalignment 失败 | 同上 |
| vector_load/LDS.128、K-major/XOR weight layouts | 未建立稳定完整调用收益；不能假设减少指令必然更快 | 同上、`docs/offset_vector_hypothesis.md` |
| warp MMA 替代 WGMMA | 正确但 B8 约152 μs，比其父版本慢 | `docs/baseline_notes.md` |
| producer warp 解码，2/4/8 warps | 2/4版显著回退；8版曾超时，无有效吞吐 | 同上 |
| 2/3 stage、更多 SM/更少 SM、寄存器配额 | 多数变慢；未作为最终收益，避免仅做参数扫描 | 同上 |
| 10-stage compact/7-stage full、最初 adaptive6 | 正确但没有收益；最终仅后来的 offset+B4 六级有效 | 同上 |
| static-stage addressing、single fragment、load batching | 编译/寄存器/地址权衡未稳定获益 | 同上、`docs/interleave_hypothesis.md` |
| early combine、取消 defer fill | 正确但完整调用没有收益 | 同上、`docs/grid_combine.md` |
| global-load combine、4 warps/CTA combine | 未优于简单 grid-wide TMA combine | `docs/grid_combine.md` |
| 一 warpgroup、true BM8、132/264 CTA | 部分正确但约130.75–133.23 μs，不胜当时约128 μs | `docs/one_warpgroup.md`、`docs/bm8_specialization.md` |
| 两个 outstanding K128 WGMMA / group4/8 | 初版 C7514 使操作串行；真正 wait1 版仍无稳定增益 | `docs/two_inflight.md` |
| 独立 B7、joint B5/6/7、L2-only/phase-specific ring | 正确但大多129–132 μs；后续6变体仍慢于126.5–127.1 μs | `docs/math_pipeline_probe.md`、`docs/l2_depth_results.md` |
| B loader placement、SFB first、warp registers、readiness | 未建立新 B8 收益；probe 是诊断 | `docs/loader_readiness.md` |
| one waiting warp + WG barrier | 减少 polling 但新增 join；约129.18 μs，拒绝 | `docs/consumer_wait_hypothesis.md` |
| count非零过滤、提前 count-ready、parallel/rank sums、prefix lookup | 多数 mixed/regressing；保留的仅是前节明确列出的计数方案 | `docs/counts_parallel.md`、`rank_recv_counts.md`、`early_count_publication.md`、`scheduler_prefix_lookup.md` |
| all-CTA known-generation waits / grouped completion | 没有额外稳定收益；最后CTA发布方案另行保留 | `docs/completion_controls.md`、`all_cta_wait_plan.md`、`head_barrier_screens.md` |
| B8 dynamic L1 all/after-first | mixed/regressing；不能误开启为默认 | `docs/dynamic_l1.md` |
| L1 tail split-K、onefrag/reload/register variants | 正确候选无跨seed稳定收益，部分仅 CPU/spill 探针 | `docs/l1_tail_split.md` |
| half B transport / overlap / half credits | B8约125.77/126.09 μs，不胜约125.11 μs | `docs/half_b_transport.md`、`half_b_credits.md` |
| L2 persistent scale slab | 约126.44 μs，read仍约334MB，无收益 | `docs/scale_cache.md` |
| 去 descriptor prefetch、简化 prologue barrier、PDL off | 微小/混合收益或回退，没有保留 | `docs/pruned_descriptors.md`、`single_prologue_barrier.md`、`pdl_control.md` |
| N128 narrow tile / K64 内部量化 | 改了算法，原 FP32 gate最高约0.0227>0.015；独立K64 ref通过不等于原合同通过；1CTA约139 μs、2CTA约125–127 μs，无优势 | `docs/narrow_tile_hypothesis.md` |
| 三 CTA/SM register probe | PTXAS target80 regs但需要≥90；进一步拆wide fallback后168/216B stack和大量local，未 GPU验证 | 同上、`analysis/narrow_three_cta_register_probe/` |
| 全 bucket LDSM / row grouping | hot regression；缩为 N8 保留带限定的checkpoint | `docs/int4_ldmatrix.md` |
| N8 B8六级 stage | 三seed delta +0.123/+0.085/+0.662 μs，拒绝 | `docs/ldmatrix_stage_interaction.md` |
| paired barrier，16KiB×2 vs32KiB一次copy | screen173正确，B8 126.834/125.637 μs，control124.066–124.235，拒绝 | `docs/bulk_pair_transport_hypothesis.md` |
| global SF late/early | screen174正确，125.196/125.628 μs，control124.172–124.755，拒绝 | `docs/direct_sf_hypothesis.md` |
| weight-only TMA ceiling | 111.295 μs/~88%，264CTA版106.852 μs/~91%；省略了计算通信，**不是有效MoE候选** | `docs/weight_read_ceiling.md` |
| phase/readiness/globaltimer probes | 仅用于提出假设；不能将重叠区间相加或当优化收益 | `docs/phase_envelopes.md`、`docs/n8_phase_envelopes.md` |

最新 screen175 仅诊断：rank4 B8 last math 约114.1–114.3 μs（相对 post-PDL anchor），最后 barrier exit 再晚约3.3 μs，包含 CTA/peer skew；L1/L2 已有重叠。无需重新“实现第一/第二GEMM重叠”。

历史笔记包含当时的 `pending`、`not retained yet`、`active` 等过程状态；**最终处置以本交接、当前 README 和 commit 链为准**。不要执行旧 `start_*.py` 以“补完 pending”，它们可能覆盖旧记录、自动启动长任务或 stage/commit 过时源码。

## 7. 环境与包加载：先确认再测试

以下命令供后续明确恢复测试时使用，本次交接没有执行 GPU 测试。

```bash
ssh slime_dev1
source /opt/sglang-cu130/bin/activate
export DG_REPO=/gxl-workspace/github/sgl-project/DeepGEMM
export EXP="$DG_REPO/experiments/sm90_int4_b48_20261210"
export WT="$EXP/retained"
export CASE_DIR="$WT/tests/experimental/sm90_int4_b48"
export CUDA_HOME=/opt/sglang-cu130/lib/python3.12/site-packages/nvidia/cu13
export LD_LIBRARY_PATH="/opt/sglang-cu130/compat:$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$WT/build/editable${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export RUN_ID="resume_$(date +%Y%m%d-%H%M%S)"
export OUT="$EXP/runs/$RUN_ID"
mkdir -p "$OUT"
export DG_JIT_CACHE_DIR="$OUT/jit_cache"
cd /tmp
git -C "$WT" status --short
git -C "$WT" log -1 --oneline
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
python - <<'PY'
import pathlib, deep_gemm
print('loaded:', deep_gemm.__file__)
assert pathlib.Path(deep_gemm.__file__).resolve() == pathlib.Path(
    '/gxl-workspace/github/sgl-project/DeepGEMM/experiments/sm90_int4_b48_20261210/retained/sgl_deep_gemm/__init__.py')
assert hasattr(deep_gemm, 'fp8_int4_mega_moe')
PY
```

首次 JIT 需要编译，不把编译/准备时间混入 steady-state。不要让 CPU native/JIT 编译、另一个 GPU benchmark 或 NCU 同时运行。本机自动 keepalive supervisor PID60 在本次检查仍运行，GPU compute process 列表当时为空；这是时点快照，启动测试前重查。不能杀 keepalive 或他人进程；现有 bench 会等待短暂 keepalive worker 退出，超时就停止当前测试。

### 7.1 已验证的文件身份

| 文件 | SHA256 |
|---|---|
| main kernel `.cuh` | `0433326212c62c1686e4ef2d96fb36c74beaeaf9ab102f878d6dd62dbf5213e6` |
| `sm90_int4_decode.cuh` | `e5bfeb1cd5e2e372f7b9a8882099e8d8db9075588117308e473a8b1d5cd2f26a` |
| scheduler `.cuh` | `c1ba62cb25483a3f92e2798b0c113f11af28fce25666aa04917127953285eb66` |
| `deep_gemm/mega/int4.py` | `fb1da2a0eadf1761459a276f21e42fde52c1ceb696766d0235a6e17255451ad7` |
| native `_C.so` | `11e536fbc778b5773c6040b0663ab209b5fbb774792f1a40d0235db9fd10f578` |

Python `/opt/sglang-cu130/bin/python`（3.12）；NCU `/opt/nvidia/nsight-compute/2025.2.1/ncu`；历史 nvcc13.0.88 位于 `$CUDA_HOME/bin/nvcc`；反汇编工具 `/usr/local/cuda/bin/{cuobjdump,nvdisasm}` 为12.9。固定 submodule gitlink：CUTLASS `2c85f497547eb441f0fe80bfb0fb2e6f9add1719`，deep_jit `6e4bba88ee9e73a0986714f7f6bb45590ebeb04d`。本次 `git submodule status` 前缀为 `-`，新 worktree 重建前应初始化，不能只假定有完整源码。

### 7.2 需要重建时

改 JIT headers / Python 后，新进程与新 candidate cache 可加载变更；改 native Torch registration/host binding 后必须重新构建 `_C.so`。不要改一个 candidate 的头文件却复用另一个 candidate 的 native binary。

仓库已提供 editable 脚本：

```bash
# 仅在明确要构建并切换当前虚拟环境的安装时执行。
cd "$WT"
bash develop_sgl_deep_gemm.sh
cd /tmp
python -c 'import deep_gemm; print(deep_gemm.__file__)'
```

脚本会初始化 submodules、创建 `build/editable` symlinks、构建 native，并执行 `pip install --no-build-isolation --no-deps -e build/editable`。它会改变该环境的全局包指向；仅测试现有 WT 时不需要运行。若只需隔离构建，参考脚本完成 staging 和 `sgl_deep_gemm/build_ext.py`，以 `PYTHONPATH` 选择包，省去 pip 安装。`libdw-dev` 是历史 native 构建依赖。

## 8. 正确性：命令、覆盖和已知失败

在第7节环境下，从 `/tmp` 执行以下已入库脚本，保留 stdout/stderr 与退出码；若用 `tee`，开启 `set -o pipefail`。

```bash
set -o pipefail
python -m torch.distributed.run --standalone --nproc_per_node=8 \
  "$CASE_DIR/test_sm90_int4_mega_moe.py" \
  --tokens 4 8 --routes random hot masked empty uneven \
  2>&1 | tee "$OUT/correctness.log"

python -m torch.distributed.run --standalone --nproc_per_node=8 \
  "$CASE_DIR/test_route_switch.py" --tokens 4 8 \
  2>&1 | tee "$OUT/route_switch.log"

python -m torch.distributed.run --standalone --nproc_per_node=8 \
  "$CASE_DIR/test_barrier_generations.py" --tokens 4 8 --replays 128 \
  2>&1 | tee "$OUT/generations.log"
```

generation 脚本即使传4/8也自动插入generic16；20个route/size case ×128 replay =2560次，使用同一个 symmetric buffer，包含2ms轮换rank延迟和generation切换。结果检查 finite、FP32 reference error、累计 expert stats，不能只看“kernel没挂”。

边界/通用格式另测：

```bash
python -m torch.distributed.run --standalone --nproc_per_node=8 \
  "$CASE_DIR/test_sm90_int4_mega_moe.py" \
  --tokens 16 17 32 --routes random hot masked empty uneven \
  2>&1 | tee "$OUT/boundaries.log"

python -m torch.distributed.run --standalone --nproc_per_node=8 \
  "$EXP/harness/test_generic_formats.py" \
  2>&1 | tee "$OUT/generic_formats.log"
```

`test_generic_formats.py` 位于机上实验 harness，未包含在最初的正式测试目录；检查脚本依赖后使用。权重CPU格式测试与SGLang接入测试见 `$WT/sgl_deep_gemm/tests/test_sm90_int4_weights.py`、`test_sglang_sm90_int4.py`，后者需要同时导入指定 SGLang checkout。

### 已知数值限定，必须传递给下一位 agent

1. **扩展 ramp gate 失败**：

```bash
B48_WEIGHT_PATTERN=ramp B48_CHECKPOINT_PACKING=1 \
python -m torch.distributed.run --standalone --nproc_per_node=8 \
  "$CASE_DIR/test_offset_extremes.py" --tokens 4 8 --routes uneven \
  2>&1 | tee "$OUT/known_ramp_failure.log"
```

历史 rank3 在输入取负/专家ID切换后 B4/B8 L2≈0.01819569/0.01819661，超过0.015。parent/trial同样失败；同进程bitwise相同仅证明N8没有引入差异，不能把失败改为通过。证据 `analysis/ldmatrix_n8_ramp_pair_outputs.json`、screens165–167。

2. **hot B17 非逐位重复**：counts checkpoint 审计2/7 rank-replays差异，最大绝对差0.00390625；finite、stats正确、L2≤0.008357，但 determinism 未解决。证据 `analysis/counts_boundary_audit.json`。不同历史审计复现比例不同，不要将2/7泛化成固定概率。
3. narrow N128/K64 候选原0.015 reference gate失败；换reference/K粒度后“通过”不属于原目标。
4. 本轮算子测试不证明整checkpoint精度、长文本质量或真实PD正确性。新增改动保持原容差，保留所有失败样本。

## 9. 持续吞吐与公平 A/B

基础复现：

```bash
python -m torch.distributed.run --standalone --nproc_per_node=8 \
  "$CASE_DIR/bench_b48.py" \
  --tokens 4 8 --capacity 16 --iterations 100 --repeats 9 \
  --seed 101 --route random --output "$OUT/bench_seed101.json" \
  2>&1 | tee "$OUT/bench_seed101.log"
```

再以独立输出文件跑seed202、303和hot route；串行进行。相同FP32 scales/weights/routes、相同SM配置、capacity、quantization和完整调用范围必须固定。

协议：capture完整调用 → Graph预热10次 → 连续replay100次 → 最后一次同步；分别记录 CUDA Event total/100 和 wall total/100。每block先取8rank最大值，再在9个block上取median。不是先各rank取median再max，也不是每次replay同步。kernel-only NCU时间不能替代此值。

当前 `bench_b48.py` 是 Mega vs DeepEP 两个 Graph 的基本对照。小幅新优化应增加同进程 candidate/control fixture，固定输入和 symmetric buffer，交替 replay 顺序，并平衡 capture 顺序；v2 fixture + `bench_ldmatrix_n8_twograph.py`、`bench_ldmatrix_n8_first_replay.py` 为历史参考。不要直接复用硬编码旧版本 selector 当作新候选；先独立编译并比较实际SASS。

曾经的 `head_pair_fixture` v1 因selector导致control/prologue生成代码不同而无效，screen121带 `INVALID.txt`；v2 native SHA为 `0b0d8d72a91aec6021729b1b0100b8832dd48a4f9ee1b585b93b13f3f13e7f95`。同进程共享输入不等于编译产物一致。

不能挑最快seed、删outlier、扣除估计Graph偏差或改accuracy gate。小于约0.3–0.4 μs的差异尤其需要A/A与双capture顺序。保留所有rank、block、wall/event、编译哈希及退出状态。

## 10. NCU：一 rank 注入，七 rank 普通执行

用户确认的口径是 **`--clock-control base --cache-control none`**。`base`不是cache-control合法值。

当前可复用入口：`$EXP/harness/launch_profile_ldmatrix_lean.py`。它创建唯一profile目录，启动NCU和只读monitor后打印PID；**启动成功不表示采集完成**。

```bash
# 先完成正确性、编译和无 profiler 吞吐；确认没有其他测试运行。
python "$EXP/harness/launch_profile_ldmatrix_lean.py" \
  "int4-b48-handoff-${RUN_ID}-b8-r4" \
  --candidate retained_staged --tokens 8 --rank 4 --kind smoke
```

B4另开唯一名称，串行执行。若做A/B，应将control与candidate的实际包/source/cache固定，不使用会随编辑变化的共享路径；历史父版本是 `head_b4_dynamic_l1`，N8是 `head_int4_ldmatrix_n8`。当前 `retained_staged` 指向4e4b962有效头文件，但新的试验仍需记录其hash。

脚本实际采用：

```text
/opt/nvidia/nsight-compute/2025.2.1/ncu
--clock-control base --cache-control none
--target-processes application-only --devices 4
--replay-mode application --app-replay-mode strict
--profile-from-start off
--kernel-name regex:sm90_fp8_fp4_mega_moe_impl|b48_ncu_prime
--launch-count 4
--metrics gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed
```

4次包含1个显式prime和3个主kernel。`profile_driver_port_safe.py` 为每次application pass组织全部8rank，并清理七个peer的NCU注入环境；`bench_ncu_primed_v2.py` 在prime后预热同一个Graph10次，再采3次。不能把八个互相通信的rank全部独立注入多pass profiler，否则会放大等待。

完成后：

```bash
export PROFILE_RUN="$DG_REPO/profile/int4-b48-handoff-${RUN_ID}-b8-r4"
python "$EXP/harness/read_profiles.py" "$PROFILE_RUN"
```

检查 `reports/smoke.ncu-rep`、`output.log`、`analysis/actions.json`，必须正好三个主kernel且无异常/超时，保留prime记录但不纳入主kernel统计。记录每个样本的时长、read/write、DRAM百分比、实际时钟与telemetry；对比profiled和timed的实际SASS。旧SourceCounters把时长放大到约333–339 μs，不能把其中stall占比解释成正常运行的关键路径比例。

现成NCU结果：`$DG_REPO/profile/int4-b48-ldmatrix-n8-lean-{control,trial}-b{4,8}-r4-20261211`；汇总 `$EXP/analysis/ldmatrix_n8_lean_ncu.json`。

## 11. 历史诊断与下一步（尚未实现）

原始记录证明：很多长wait包含工作负载偏斜、其他rank较慢、已结束warp等待。不能把profile上的barrier热点直接等价成可删除的时间。阶段探针需要同binary on/off及未插桩control；不能跨GPU直接相减globaltimer，也不能将L1/L2重叠envelope相加。

如果用户恢复优化，两个尚有结构性空间但没有效果承诺的方向：

1. **拆分small-M热路径与dense fallback的资源约束。** 先前three-CTA编译限制追到wide fallback WGMMA；需要保持hot-route功能、Graph动态路由、寄存器与shared资源可用。已有80reg CPU探针编译失败/重写后大量spill，不是已实现的3CTA优化。
2. **N128 tile同时保留K128内部量化。** 需要跨tile的SwiGLU scale reduction及正确同步。旧N128/K64版本改变了数值合同且无性能优势，不是这一方案的成功原型。

在当前暂停状态不开展上述工作。若恢复，先复现当前control与已知失败，再只做一个可证伪假设；CPU编译/SASS/资源→原始正确性/route switch→完整调用配对→hot/boundary/generation→匹配NCU→独立commit。更多stage、prefetch distance、register budget和B8 dynamic ticket已探索很多，除非有新机制/证据，不继续盲扫。

## 12. SGLang 服务接入与历史服务结果边界

启动脚本逻辑路径：

```text
/gxl-workspace/sglang/aim_infer/sglang-script/github-sgl-dev/start_decode.sh
```

实际解析到：

```text
/mnt/tidal-alsh01/dataset/pai/gaoxinlong/aim_infer/sglang-script/github-sgl-dev/start_decode.sh
```

当前脚本默认 `MOE_A2A_BACKEND=megamoe`；`deepep` 时增加 `--deepep-mode low_latency`；`--fake` 使用fake传输。配置TP8/EP8/attention-DP8，max-running-requests64，graph batch1/2/4/8/16/32；Mega buffer cap环境变量默认64。**buffer capacity64不等于本轮B4/B8 specialization必然命中**，下一次服务评估必须检查实际传递的global bound和JIT模板。

若之后明确要部署/服务对比，先保证服务进程加载当前WT包。例：在上述环境中 `MOE_A2A_BACKEND=megamoe bash .../start_decode.sh --fake`，另一轮用deepep；两个8卡服务串行，保存启动日志、实际包/source/native/JIT哈希、模型与全部参数。本次没有执行这些服务操作。

用户指定的压测命令保留如下（修正PYTHONPATH shell展开，输出文件名用常规下划线）：

```bash
source /opt/sglang-cu130/bin/activate
export PYTHONPATH="/gxl-workspace/sglang/python${PYTHONPATH:+:$PYTHONPATH}"
export no_proxy="localhost,127.0.0.1"
export NO_PROXY="$no_proxy"
cd /gxl-workspace/sglang/aim_infer/sglang-script/github-sgl-dev
mkdir -p diagnostics
python -u -m sglang.benchmark.serving \
  --backend sglang --base-url http://127.0.0.1:10000 \
  --model /mnt/tidal-alsh01/dataset/pai/gaoxinlong/model/qwen35-397b-a17b-1200-w4a8-kvfp8 \
  --dataset-name random-ids --tokenize-prompt \
  --random-input-len 62000 --random-output-len 325 --random-range-ratio 1 \
  --num-prompts 100 --request-rate 6.4 --max-concurrency 64 \
  --warmup-requests 16 --seed 42 --fake-prefill --output-details \
  --output-file "diagnostics/decode_w4afp8_62k_osl325_qps6p4_$(date +%Y%m%d-%H%M%S).jsonl"
```

历史初版服务对照曾报告DeepEP TPOT17.823ms vs Mega16.180ms（约-9.2%），输出1694.15 vs1731.04 tokens/s；这是旧版本、固定6.4QPS、fake-prefill服务测试，服务基线为 **CUTLASS W4A8 + DeepEP**，不是本轮算子FP8-expanded DeepGEMM基线。这些值本次没有重测，不归属于4e4b962。完整模型质量、饱和吞吐、真实PD和最新优化部署收益均待独立验证。

旧服务报告本次已核验存在于远端 `/gxl-workspace/sglang/aim_infer/sglang-script/github-sgl-dev/diagnostics/mega_moe_ep8_20261210-003741/REPORT.md`，它位于 SGLang 启动脚本的 diagnostics 下，不在 DeepGEMM 实验根目录。已归档到 `handoff/history/historical_serving_20261210.md`；本地原副本为 `/Users/gaoxinlong/workspace/github/DeepGEMM/experiments/sm90_int4_mega_moe/serving/mega_moe_ep8_20261210-003741/REPORT.md`。报告中“当前服务正在运行”是历史状态，不代表本次仍在运行。

## 13. 证据索引、查找方法和归档边界

本交接提交包含：

- `HANDOFF.md`：当前入口与最终处置。
- `README.md`：当前性能、数值、测量限定。
- `handoff/live_state.json`：本次实时Git/路径/哈希/环境快照；没有性能重测。
- `handoff/manifest.json`：241候选与41native build映射，保留原始定义。
- `handoff/measurements.json`：947测量行，保留`excluded`/`diagnostic_only`等字段。
- `handoff/experiment_index.json`：candidate→screen/job→run/patch/artifact 的机器可查索引。
- `handoff/history/*.md`：54份历史笔记原文快照，包含失败和当时的中间状态。
- `handoff/evidence/*.json`：基线/当前原始结果、关键正确性/NCU/Graph偏差/最终拒绝实验的汇总。

大型原始 `.ncu-rep`、cubin/SASS、完整logs、candidate包和JIT缓存仍在机上EXP/主repo profile及本地镜像，**没有全部放入Git**。git clone拿到核心代码、正式测试和本交接的轻量证据，不会自动拿到整个机上实验目录。历史notes中的相对路径以原EXP为根解释，归档快照中的“pending”不是自动执行指令。

查单个候选示例（无需GPU）：

```bash
python - "$CASE_DIR/handoff/experiment_index.json" head_ldmatrix_bulk_pair <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print(json.dumps(d['candidates'].get(sys.argv[2]), ensure_ascii=False, indent=2))
PY
```

原始run一般为 `$EXP/runs/<name>/{command.json,output.log,exit_code,result.json}`；没有`result.json`的正确性/编译任务应看日志和退出码。screen定义在`$EXP/harness/screen*.json`，早期部分在EXP顶层。源patch在`$EXP/analysis/patches/`，native host patch和header patch必须配套。不要仅从candidate目录名判断最终是否保留；以commit链和结果处置为准。

当前状态检查优先级：**实时Git/包路径 → 本交接/当前README → 原始result和SASS → 历史笔记**。迁移、重建或新提交后，旧文件hash/测试结果都需要重新确认。
