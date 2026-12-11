# Decode-only serving：Mega MoE 与 DeepEP

已将 Mega MoE 应用到 `slime_dev1` 的完整 Qwen3.5-397B-A17B W4A8 decode 服务。按指定的 62k 输入、325 输出、6.4 QPS workload，两边各跑两轮。**平均 TPOT 降低 9.22%，平均请求耗时降低 9.16%，实测输出吞吐提高 2.18%。**

## 服务和启动脚本

当前服务保留为 `megamoe`，监听 `http://127.0.0.1:10000`，fake-prefill decode-only 模式。健康状态与 PID 记录在 `state.json`。

实际启动脚本：`/gxl-workspace/sglang/aim_infer/sglang-script/github-sgl-dev/start_decode.sh`（该目录位于 aim_infer 挂载路径）。默认后端已改为 `megamoe`；通过 `MOE_A2A_BACKEND=deepep` 可选择原来的 low-latency 对照。原脚本完整备份为 `start_decode.original.sh`，变更为 `start_decode.patch`。

Mega MoE 设置 `SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK=64`，与脚本 `--max-running-requests 64` 对应；物理 buffer 可向上对齐，调度保留逻辑上限。当前服务已经运行，以下命令用于以后重新启动，不能在现有服务占用端口时重复启动：

```bash
source /opt/sglang-cu130/bin/activate
cd /gxl-workspace/sglang/aim_infer/sglang-script/github-sgl-dev
# 默认 Mega MoE
bash start_decode.sh --fake
# 选择 DeepEP 对照
MOE_A2A_BACKEND=deepep bash start_decode.sh --fake
```

## 指定 workload 的实测结果

| 后端 / 轮次 | 输出 token/s | Mean TPOT ms | P95 TPOT ms | Mean E2E s |
|---|---:|---:|---:|---:|
| deepep R1 | 1699.26 | 17.688 | 18.772 | 5.783 |
| deepep R2 | 1689.07 | 17.959 | 19.032 | 5.873 |
| megamoe R1 | 1732.07 | 15.884 | 16.706 | 5.200 |
| megamoe R2 | 1730.01 | 16.477 | 17.481 | 5.389 |

| 两轮汇总 | DeepEP | Mega MoE | 变化 |
|---|---:|---:|---:|
| 输出 token/s | 1694.15 | 1731.04 | +2.18% |
| Mean TPOT ms | 17.823 | 16.180 | -9.22% |
| Mean E2E s | 5.828 | 5.294 | -9.16% |
| 成功请求 | 200/200 | 200/200 | 全部成功 |
| 输出 token | 65,000 | 65,000 | 每请求均为 325 |

输出吞吐按两轮总输出 token / 两轮总时长计算；平均延迟按请求数加权。P95 保留各轮值，不把两轮 P95 的平均误称为合并 P95。`analyze.py` 可重新生成 `comparison.json` 并校验长度、错误和关键服务配置。

固定发压为 6.4 QPS，最大并发 64。实际峰值并发 DeepEP 为 50/52，Mega MoE 为 46/47；测得的 token/s 包含请求到达过程与尾部排空，**不是饱和吞吐或最大 QPS**。该负载下更明确的收益是 TPOT 和请求耗时下降。两轮结果都显示 TPOT 改善；这些数据不构成更多负载下的统计保证。

## 公平性和测量范围

使用用户给定的压测参数：`random-ids`、`--tokenize-prompt`、输入 62000、输出 325、range ratio 1、100 prompts、request rate 6.4、max concurrency 64、warmup requests 16、seed 42、`--fake-prefill`、`--output-details`。完整参数保存在 `benchmark.py` 及 `*-benchmark-command.json`。修正了原命令中 PYTHONPATH 的 shell 展开写法。

两边保持：同一 checkpoint `/mnt/tidal-alsh01/dataset/pai/gaoxinlong/model/qwen35-397b-a17b-1200-w4a8-kvfp8`，TP8 / EP8 / attention-DP8 / PP1，`w4afp8`，FP8 KV，mem-fraction 0.80，FA3 + FlashInfer decode attention，Triton linear attention，CUDA graph batch `[1,2,4,8,16,32]`，相同随机种子与调度设置。服务实际配置来自各自 `*-get_server_info.json`，关键配置一致性已自动检查。

顺序为 DeepEP 两轮 → 原生格式/零 scale 验证与修复 → Mega MoE 两轮。正式测量都在健康检查、模型加载、图捕获及服务预热完成后启动，且每轮另有 16 个 benchmark warmup 请求。没有在 timed serving 测量期间并行跑 GPU 测试或 profiler。

服务日志抽样的 446 条 DeepEP、476 条 Mega MoE decode batch 记录全部为 `cuda graph: True`，未出现 retraction。API 报告 KV token 容量分别为 1,396,864 和 1,395,520，容量差很小，测量无回退/挤出记录。

此处 DeepEP 对照实际为 **CUTLASS W4A8 + DeepEP low_latency**，Mega MoE 为 **INT4×FP8 fused Mega MoE**，两边都读取同一 INT4 checkpoint。它与上一轮“INT4 数值展开为 FP8 DeepGEMM”的微基准不同。

比较范围包含通信、GEMM 融合及各后端的量化策略：DeepEP 路径将 dispatch 的 FP8 per-group payload 再量化到 checkpoint 的 tensorwise activation scale，使用 BF16 权重 scale；Mega MoE 使用动态 per-token K128 FP8 activation scale、FP32 权重 scale，并在 fused 路径中处理 router 权重。没有声称两路 bitwise 相等或将全部收益归因于通信。

`fake-prefill` 跳过真实 prefill 和 KV 传输，执行真实 decode 计算。因此这些数据用于 decode 性能判断，不验证真实 prompt 的回答质量或端到端 PD 精度。

## 为实际 checkpoint 补齐的支持

1. 原生 `w4afp8` loader 在 CUTLASS scale interleave 前读取 signed INT4 packed bytes 与原始 per-channel K128 scales，转换到 Mega MoE tiled layout；保留 compressed-tensors 入口。
2. 完整模型第一次启动被“scale 必须大于零”的旧检查拒绝。直接检查 checkpoint，layer0 expert0 gate/up 各有 29,792/32,768 个零 scale，没有负值或非有限值。零 scale 对应合法的零反量化分组。改为接受有限、非负 scale，仍拒绝负数、NaN 和 Inf。
3. CPU 6 项契约测试通过；原生 W4AFP8 正 scale、原 compressed-tensors 回归、原生零 scale 三组各 6 项 EP8 load/graph 测试通过，包含 idle ranks、容量 16/256。零 scale 组最大 relative L2 0.004066。
4. 完整 checkpoint 随后成功加载，四轮正式压测共 400 个请求均成功。首次启动失败日志与 checkpoint scale 样本保留，未混入正式压测结果。

代码提交（开发机本地，未 push）：

- SGLang `3db539e1b1e6de02e51098b9e7fcfa0754f7d4d9`：native W4AFP8 → SM90 INT4 Mega MoE。
- DeepGEMM `94bc0b51f60b7691aa68172bb92d4592e5167794`：零 scale 与 native loader 测试。
- 启动脚本所在 aim_infer 目录不是 Git 仓库；修改、原文件和 patch 均保留。

DeepGEMM 继续使用 CU130 环境中的 editable 安装，Python 修改直接来自源码，未重新安装非 editable wheel。

## 复现与证据

开发机实验目录：`/gxl-workspace/sglang/aim_infer/sglang-script/github-sgl-dev/diagnostics/mega_moe_ep8_20261210-003741/`。

- `benchmark.py`：等待健康状态并跑指定参数，`python benchmark.py megamoe` 在已启动的对应服务上跑两轮。
- `deepep-r1/r2.jsonl`、`megamoe-r1/r2.jsonl`：逐请求数据与汇总。
- `comparison.json`、`analyze.py`：可重复计算的汇总与配置校验。
- `*-server.log`、`*-get_server_info.json`：实际服务路径、CUDA Graph 和配置证据。
- `native-w4afp8-integration.log`、`compressed-tensors-regression.log`、`native-zero-scales.log`、`zero-scale-contract.log`：验证记录。
- `checkpoint-scale-sample.json`、`megamoe-startup-zero-scale-rejected.log`：兼容性问题的直接证据。
- `implementation-manifest.json`、`sglang_head.patch`、`deepgemm_head.patch`、`start_decode.patch`：源码标识和改动。
