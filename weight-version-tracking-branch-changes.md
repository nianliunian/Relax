# PR #669 分支修改文档（agentic/weight-version-tracking）

> 对应 PR：[redai-studio/Relax#669](https://github.com/redai-studio/Relax/pull/669)，任务 No.15。
> 分支头：`77ce4175`（2026-12-08），基线：上游 `main`（merge-base `5b94c7eb`）。
> 规模：49 个文件，+6157 行（代码约 2000 行，测试约 4100 行）。CI 全绿。
>
> 配套零基础学习文档见 `weight-version-tracking-learning-guide.md`（背景概念与开发全过程）；
> 本文只列"分支改了什么"，按数据流顺序组织。

---

## 总览：这个分支让观测流多了什么

```
生成侧（rollout）                          训练侧（train）                 离线
┌──────────────────────────┐            ┌──────────────────────┐      ┌──────────────────┐
│ session/service.py        │            │ backends/megatron/   │      │ version_audit.py │
│ attempt 边界采集 spans ────┼── IR ──▶   │ actor.py 按模式取     │      │ join 两流，输出   │
│ finalize 起点采样完成戳    │  MsgNode   │ consumed_weight_     │────▶ │ per-session/turn │
└──────────────────────────┘   │         │ version               │      │ /segment 滞后     │
                               ▼         └──────────┬───────────┘      └──────────────────┘
                 trajectory 流（schema 3.1.0）       ▼
                 lineage 节点带 spans      train 流（schema 3.2.0）
                                          consumed_weight_version
                                          + final_loss_mask（可选）
```

两处既有行为修复（不是加法观测）：DCS 版本计数只认 rollout 发布；传统 LoRA adapter 发布后给引擎打版本戳。

---

## 代码修改明细（10 个代码文件 + 1 个新增 CLI）

### 1. 类型与生成侧采集

| 文件 | 增量 | 内容 |
|---|---|---|
| `relax/utils/types.py` | +18 | `WeightVersionSpan`（version, token_start, token_end, attempt_seq，frozen dataclass）+ `Sample.weight_version_spans`。坐标是 resp 节点内相对区间，`build_sample` 展平成整条 response 连续坐标 |
| `relax/agentic/session/state.py` | +22 | forest 节点增加 `weight_version_spans` / `pending_weight_version_spans` / `weight_version_attempt_count` 字段 |
| `relax/agentic/session/service.py` | +153 | ① generate attempt 边界采集 spans（只经 `_terminal_response_locked → append_resp` 进 forest，被取消/abort 丢弃的 IR 不进任何流）；② `_completion_weight_version`：finalize 起点采样完成戳——managed LoRA 读发布账本 `status().default_version`，普通路径恒为未知，绝不顶替 |
| `relax/agentic/observability.py` | +9 | lineage 节点快照 spans（trajectory 流 schema 升至 `3.1.0`） |
| `relax/agentic/pipeline/runtime.py` | +31 | `get_default_weight_version`：finalize 时对单个已发现 worker 的一次 GET 探针，受 2s 上限与观测开关门控。只作为独立 `engine_default_lag` 近似列，绝不充当完成戳 |
| `relax/engine/lora_versions/runtime.py` | +10 | 发布账本快照 `status()`：与 commit 同一事件循环，天然全序，供完成戳采样 |
| `relax/engine/lora_versions/training.py` | +37 | `published-ordinals.json`：version_id → 连续成功发布序号的映射，rank 0 原子写进共享 artifact 目录；写失败不拖垮发布本身（审计按未知年龄处理） |

### 2. 训练侧打点

| 文件 | 增量 | 内容 |
|---|---|---|
| `relax/backends/megatron/actor.py` | +32 | `_consumed_weight_version`：按权重管理模式取消费版本——colocate/hybrid 读 `weight_updater.weight_version`；fully-async 读 backend 的 `published_weight_version`（managed LoRA 与传统 DCS 各归其位）；offline SFT 无发布，返回 None |
| `relax/backends/megatron/loss.py` | +101 | loss 侧最终目标 mask 推导：OPSM 整序列清零、TIS clamp 之后 mask 是什么。只在有消费方（replay 捕获或 agentic-obs update 活跃）时推导，普通 loss 数学从不碰它；CP 口径经 `_micro_batch_cp_size` 对齐 |
| `relax/backends/megatron/model.py` | +11 | `observe_train_step` 透传 `consumed_weight_version` |
| `relax/utils/agentic_obs/train_hooks.py` | +184 | `record_final_loss_masks` / `final_mask_observation_active`：loss 侧最终 mask 进 train 记录（`final_loss_mask.ranges`），缺失记 `final_mask_missing_sample_count`，不回退到输入 mask |
| `relax/utils/agentic_obs/records.py` | +7 | train 流 schema 升至 `3.2.0`，记录带 `consumed_weight_version` |
| `relax/utils/replay/capture_hooks.py` | +12 | replay bundle 新增 `final_loss_masks` payload（detached，无 CPU sync） |

### 3. DCS 行为修复

| 文件 | 增量 | 内容 |
|---|---|---|
| `relax/distributed/checkpoint_service/backends/device_direct.py` | +64 | ① `weight_sync_attempts` 与 `weight_version` 分离：仅 actor_fwd 的同步（推理恢复时给参考模型补权重）不再推进 `weight_version`，rollout 继续服务上次发布版本；② 新增 `published_weight_version` 属性：managed LoRA 模式读 publisher 自己的发布序号（capacity-skipped 的 step 不前进），传统模式读 `weight_version`；③ 传统 adapter 模式：`/update_lora_from_distributed` 确认后、恢复生成前，对全部 rollout 引擎调 `/update_weight_version` 打当前序号（位于 pause 窗口与分布式锁 try 块内，失败走既有 push_error 全 rank 失败路径：锁释放、生成保持暂停、下次同步重推） |

### 4. 离线审计 CLI（新增）

| 文件 | 增量 | 内容 |
|---|---|---|
| `relax/utils/agentic_obs/version_audit.py` | 新增 1043 行 | 按 `sample_export_id` join trajectory × train 两流。输出：per-session/turn/segment 明细（`sample → session → turn → attempt → token 区间 → 来源版本 → 消费时年龄`）与 run 级汇总（oldest/newest/token 加权滞后、generation_span vs 消费滞后区分、span/token/sample 三口径缺失率、`engine_default_lag` 独立列、`mask_space: "training_input"` 标明口径）。容错：只容忍 JSONL 撕裂尾行（多字节中断也算尾行），内部损坏必报错；overflow train 分片按数值序排列；`--lora-artifact-dir` 给出但映射缺失/损坏/为空 → 全部年龄未知 + warning，绝不回退到带空档的原始 id。全部片段未知的样本仍能算出 `engine_default_lag` |

---

## 文档修改（7 个文件）

| 文件 | 内容 |
|---|---|
| `docs/{zh,en}/guide/weight-version-audit.md` | 新增（各 132 行）：指标口径定义、CLI 用法、容错行为、DCS 计数语义说明 |
| `docs/{zh,en}/guide/agentic-rollout.md` | spans 字段说明（token 区间 + 生成时版本，未知为 null）、CLI 一节、`consumed_weight_version` 说明 |
| `docs/{zh,en}/guide/trajectory-replay.md` | manifest schema 3.2.0、`final_loss_masks.pt` 可选产物、读取端不再等全局 commit 事件 |
| `docs/.vitepress/config.mts` | 中英侧边栏注册"权重版本滞后审计"页 |

---

## 测试（27 个文件，+4128 行）

**新增 7 个：**

| 文件 | 行数 | 覆盖 |
|---|---|---|
| `tests/cpu/utils/test_version_audit.py` | 1246 | CLI：join、撕裂尾行、overflow 分片、序号映射各分支、`engine_default_lag`、缺失率 |
| `tests/cpu/test_weight_version_observability.py` | 547 | 完成戳全链路：v3→v4→v5、工具等待期间发布不漏、无账本/超时/异常/观测关闭各分支 |
| `tests/cpu/test_weight_version_service.py` | 492 | session service：attempt 边界采集、空 attempt、observability-off 终态 |
| `tests/cpu/test_weight_version_train_hooks.py` | 318 | 消费打点按模式分流、最终 mask 记录 |
| `tests/cpu/test_weight_version_scenarios.py` | 230 | 验收场景：工具等待两次权重更新的可复现例子、三种指标区分、取消 IR 不进流 |
| `tests/cpu/test_weight_version_state.py` | 162 | forest 状态：spans 累加与展平坐标 |
| `tests/cpu/utils/test_weight_version_types.py` | 47 | 类型默认值与 None 版本 round-trip |

**扩展既有套件：** `test_agentic_observability`（+85，trajectory 回归走完整 session 清理）、`test_weight_sync_lifecycle`（+208，actor_fwd-only 计数、adapter 打戳与回执失败）、lora_versions `test_runtime`/`test_training`（+32）、`test_capture`（+48）、`test_agentic_obs` 系列；另对 3 个既有 DCS 夹具各补 1 行（同步尝试计数初始化）。

---

## 64 个 commit 的主题归并

| 主题 | 数量 | 代表 commit |
|---|---|---|
| 类型与 span 采集 | 4 | `3c729ece` 类型；`b9761834` 贯穿 IR/MsgNode；`8710fd1b` attempt 边界；`cf3592d1` 展平坐标对齐（F4） |
| span/消费版本落盘 | 3 | `7187e537` trajectory 流 3.1.0；`16abbfc3` train 流打点；`3b16e30f` 按模式取版本 + 3.2.0 |
| 审计 CLI | 6 | `2306a184` 核心统计；`baf9e32f` CLI；`9496afe1` join 加固；`db96bd0e` 多字节撕裂尾行；`a03d7b8e` token 加权；`d5662b2e` 只审已消费样本（F1） |
| DCS 计数修复 | 1 | `3ef045ba` 仅 rollout 发布推进版本（F3） |
| LoRA 打戳与序号 | 2 | `e60a84f1` adapter 发布后打戳；`99262d3d` 按连续成功发布计龄 |
| 完成戳 | 10 | `46a1d4f7` 完成时刻生效版本；`4e1d4f7a` 从发布账本读；`10eaaef0` 对齐 finalize 入口时刻；`d5ba33f2` 标记与账本相遇处采样；`48b52fea` 查询门控与 2s 上限；`2e68fa3b` 引擎默认版本快照；`ca0ef495` 无 span 标签也保留 engine lag；`edf91aa4`/`45d7dbf9` 导出接线 |
| loss 侧 mask（F2） | 7 | `5259d010` 捕获最终目标 mask；`ff1ba01a` 按训练 mask 加权；`e304d94a` CP 局部坐标；`c21733e6` 组合与张量配额门控；`4ffba414` 排除 GSPO+OPSM 耦合；`882a6ba7` TIS 支持集可证明性；`d73884b7` 缺失 mask 按未知 |
| 健壮性与边界 | 8 | `e7cac4c1` 观测关闭也能到终态；`e89581c6` 只容忍尾行撕裂；`82f2796e`/`ad6a0f77` 序号映射不可读/为空按未知；`57fd0735` 拒绝不可识别匹配；`3a2a5695`/`7cca1372` 优化器判定按完整更新身份 join；`921efd99` 拒绝非对象记录 |
| 文档 | 4 | `86daa877` 验收场景与报告样例；`0c11b738` 特性页；`6f5a53e5` mask 口径措辞；`4addd924` 移除近似指标的一次性上限措辞 |
| 测试与格式 | 19 | `b7624b32`/`b77ad252`/`4cc15994` DCS 回归；`0484bf3d` 共享 JSONL reader；`ac714714` 完整清理回归；`77ce4175` 精确 bundle 断言 + 夹具钉住；`ad8cb017`/`dab8485d` docformatter 等 |

---

## 评审反馈闭环（bot 看板 F1–F35）

F1（未消费样本混入总体）、F2（丢失训练 mask）、F3（DCS 尝试计数当发布序号）、F4（span 展平坐标偏移）以及后续 F6–F35（含三次同型 `all()` 空真断言）全部 resolved；两处夹具字段修复（`77ce4175`）解决 main 侧 args 直接读重构带来的 6 个 CI 失败。CI 现全绿：Unit Tests (CPU)、(H20 1-GPU)、(H20 4-GPU)、Pre-commit、4xnpu/4xgpu async、2xgpu-vl。
