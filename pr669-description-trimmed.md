## What

Agentic 异步训练的权重版本追踪与滞后审计（任务 No.15）。观测流现在可以回答：每一段成功提交的生成内容，是由哪个权重版本生成的、被训练消费时滞后了多少。

- 新增 `WeightVersionSpan` 类型；`relax/agentic/session/service.py` 在生成 attempt 边界采集 spans，贯穿 IR / `MsgNode` / `append_resp` / `build_sample`，落到 `Sample.weight_version_spans`。
- Spans 快照进 trajectory 流的 lineage 节点（schema `3.1.0`）；train 流在每个样本上打 `consumed_weight_version`（schema `3.2.0`）。
- 新增 `python -m relax.utils.agentic_obs.version_audit <run_dir>` CLI，按 `sample_export_id` join trajectories × train 两个数据流：per-session/turn/segment 视角、未知版本率三口径（span/token/sample）、生成跨度 vs 消费滞后 vs 等待滞后三种指标区分；引擎默认版本作为独立近似指标 `engine_default_lag` 单列输出，绝不顶替等待滞后。
- 两处既有行为显式变化（均为修复，详见下）：DCS 仅 actor_fwd 的同步不再推进 `weight_version`；传统 LoRA adapter 发布成功后立即把序号打到 rollout 引擎。
- schema 与行为文档见 `docs/{zh,en}/guide/weight-version-audit.md`；用户指南相应小节已更新。

## Why

Fully async 模式下，session 会跨越多次权重更新生成，还会因 abort 暂停恢复。没有按 segment 的版本关联，就无法审计数据新鲜度——无法区分"合法跨版本生成的 session"和"消费了严重陈旧数据的 session"。参考 miles PR #1891 与 #3334，并基于既有的 attempt 级字段 `Sample.weight_versions` 扩展。

关键设计决策：

- 未知版本显式呈现（`version: null`），绝不猜测为 0 或最新版本，且不进入滞后均值的分子分母。
- spans 在 lineage 节点上使用节点内相对 token 区间，经 `build_sample` 展平后在 `Sample` 上是整条 response 连续坐标——两套坐标系从不在同一流中混用。
- 审计是纯事后读取：采集只落在 `service.py` 既有异常护栏内，观测链路其余改动均为加法式 kwarg 透传。除下文注明的两处显式变化外，在 CPU 套件已验证的 colocate/hybrid 与 DCS 路径上 rollout/train 行为不变。
- **token 类指标按输入 mask 口径**（汇总以 `mask_space: "training_input"` 标明）：OPSM/TIS 会在输入 mask 快照之后继续屏蔽 token，最终训练目标口径经 loss 侧 `final_loss_mask` 另行落盘（`final_mask_space: "final_pg_loss"`），缺失按未知计入 `mask_missing_sample_count`，不回退到 span 全长。
- **等待滞后（`post_generation_lag`）的完成戳在 Session 完成事件上取得**：managed LoRA 路径读发布账本（`status.default_version`，与 span 标签同一 version_id 空间）——最后一段在 v3 生成、工具返回期间发布 v4、训练在 v5 消费时，等待滞后为 1 而不是 2。无法取得已确认发布序号时（普通路径无账本、超时、异常、观测关闭）完成戳为 `null`，按未知输出——绝不用最新片段年龄或迟到的引擎探针顶替。finalize 时的引擎侧读取只作为独立的 `engine_default_weight_version` 观测（CLI 的 `engine_default_lag` 列）。查询受观测开关门控（关闭时零额外 RPC），开启时受 2s 上限，超时按未知导出，绝不阻塞 finalize。

### 既有行为显式变化一——DCS 版本计数

仅同步 actor_fwd、不向 rollout 发布的调用（如推理恢复期间仅为参考模型补权重）不再推进 `DeviceDirectBackend.weight_version`。以「rollout 发布 → 仅 actor_fwd 刷新 → rollout 发布」为例，计数现在为 1、1、2（此前 1、2、3）；尝试计数 `weight_sync_attempts` 不受影响。这是修复：actor_fwd-only 只刷新参考模型，若计数照增，下一次真实发布会跳过一个序号，该点之后的消费滞后全部虚高 1。回归：`tests/cpu/distributed/checkpoint_service/test_weight_sync_lifecycle.py::test_actor_fwd_only_sync_does_not_publish_a_new_weight_version`。managed LoRA 使用自身发布序号，不受影响。

### 既有行为显式变化二——LoRA adapter 发布的版本戳

传统 LoRA adapter 模式（`--lora-adapter-mode`，无 managed publication）下，`/update_lora_from_distributed` 的 payload 不带版本字段，引擎版本标签会停在首次底座同步，消费年龄虚高且随训练线性增长。修复：adapter 推送确认后、恢复生成前，对全部 rollout 引擎调既有的 `/update_weight_version` 打上当前序号（与 colocate routed-experts、fsdp_turbo 的惯例一致）。调用位于 pause 窗口内、分布式锁 try 块内，失败走既有 push_error 全 rank 失败路径：锁释放、生成保持暂停、下次同步重推。回归：同文件 `test_adapter_publish_stamps_the_engine_version` 与 `test_adapter_stamp_receipt_failure_keeps_generation_paused`。

## How

1. `relax/utils/types.py`：`WeightVersionSpan` + `Sample.weight_version_spans`。
2. `relax/agentic/session/state.py` / `service.py`：spans 按 attempt 累加，只经 `_terminal_response_locked → append_resp` 进 forest（被取消/abort 的 IR 不进任何流）；完成戳经 `_completion_weight_version` 在 finalize 起点采样，两条导出分支都写 `agentic_trace.events.generation_complete_weight_version`，引擎侧迟到读取写独立的 `engine_default_weight_version`。
3. `relax/agentic/observability.py` + `relax/utils/agentic_obs/records.py`：lineage 节点携带 spans（schema `3.1.0`）。
4. `relax/backends/megatron/actor.py` + `relax/utils/agentic_obs/train_hooks.py`：按模式取 `consumed_weight_version`——colocate/hybrid 走 `weight_updater.weight_version`，fully-async 走 `DeviceDirectBackend.published_weight_version`（managed LoRA 归 publisher 序号、传统 DCS 归 `weight_version`）；loss 侧最终目标 mask 经 `record_final_loss_masks` 进 train 记录。
5. `relax/distributed/checkpoint_service/backends/device_direct.py`：adapter 发布后对引擎打版本戳。
6. `relax/utils/agentic_obs/version_audit.py`（新增）：流 join，容忍 JSONL 撕裂尾行（多字节中断也算尾行，内部损坏必报错）与 overflow train 分片；`--lora-artifact-dir` 给出但映射缺失/损坏/为空 → 全部年龄未知 + warning，绝不回退到带空档的原始 id；全部片段未知的样本仍能算出 `engine_default_lag`。

## Testing

CPU 套件（分支已 rebase 到当前 `main`）：

- 权重版本相关测试全绿：scenarios、session state/service、observability round-trip、version_audit、types/train_hooks，及扩展后的 DCS 生命周期套件（actor_fwd-only 计数、adapter 打戳与回执失败回归）。
- 全量回归 vs 合并前基线：`pytest tests/cpu` → 0 新增失败（既有环境性失败与改动前完全一致）。
- 触碰文件 `ruff check` / `ruff format` 通过；docstring 按仓库 docformatter（`--wrap-descriptions 79`）排版。

- [x] Tests pass (`pytest tests/cpu` — 差异如上)
- [x] New tests added
- [x] Documentation updated (`docs/{zh,en}/guide/weight-version-audit.md` + 用户指南小节)
- [ ] `pre-commit run --all-files` passes

## Type of Change

- [x] New feature (non-breaking change that adds functionality)
- [ ] Breaking change（含两处注明的既有行为修复——计数修正与版本戳，语义见 Why 节）

## Screenshots / Logs

审计摘要示例（来自可复现的验收场景，数值经真实 CLI 逐字节核对）：

```json
{
  "sample_count": 2,
  "lag_sample_count": 1,
  "oldest_lag_mean": 4.0,
  "oldest_lag_max": 4,
  "newest_lag_mean": 2.0,
  "token_weighted_lag_mean": 2.8,
  "generation_span_mean": 2.0,
  "span_missing_rate": 0.3333,
  "token_missing_rate": 0.2857,
  "sample_missing_rate": 0.5
}
```

```text
sample=1001 session=sess-1 turn=1 attempt=0 tokens=[0,2) version=1 age=4
sample=1001 session=sess-1 turn=2 attempt=0 tokens=[0,3) version=3 age=2
sample=1002 session=sess-2 turn=1 attempt=0 tokens=[0,2) version=None age=None
```

未知版本的样本（1002）不进入任何 lag 均值（`lag_sample_count=1`），只通过三个缺失率出现。
