# 历史证据快照

这是 2026-12-11 交接时归档的轻量文本/JSON，不会启动实验。当前结论优先读 [HANDOFF.md](../HANDOFF.md) 和 [README.md](../README.md)。优化仍为用户要求的暂停状态。

- `manifest.json`：原始 241 candidate / 41 native build 映射。
- `measurements.json`：原始 947 测量行，保留 excluded、diagnostic_only 等字段，不能将所有行当作有效性能结果。
- `experiment_index.json`：按 candidate 关联历史 screen/job、run、测量行号和 patch 哈希。包括仅有 job 定义但未进入最终 manifest 的条目，故索引键数可能大于241。
- `live_state.json`：本次只读核验的远端仓库、提交、包路径、文件哈希与 GPU 时点状态。HEAD 为交接提交之前的状态；交接提交本身用 `git log -1 -- ../HANDOFF.md` 查找。
- `history/`：54份优化历史笔记原文，另加1份早期服务报告。笔记中的 pending、active、not retained、当前服务正在运行等描述都是当时状态；它们不能覆盖当前暂停状态和最新结果。
- `evidence/`：关键基线/最终原始结果、NCU、capture偏差、失败与候选筛选结果。

历史 Markdown 内的原始相对链接保留不变，以远端实验根目录 `/gxl-workspace/github/sgl-project/DeepGEMM/experiments/sm90_int4_b48_20261210` 为参照。它们可能指向本归档未包含的原始 logs、harness 或 binary；不要把归档目录当作可直接运行的完整实验环境。历史服务报告以其文末 diagnostics 路径为参照。

核心代码和正式 correctness/bench 已在本分支；完整原始 `.ncu-rep`、candidate包、JIT缓存、SASS、日志保留在远端实验目录/主仓库 profile 及本地 KDA 镜像。不要重跑旧 start/stage/commit 协调脚本；如恢复优化，应使用新目录、新候选、固定对照并保留所有失败。
