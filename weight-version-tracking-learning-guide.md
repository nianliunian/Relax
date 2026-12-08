# 权重版本追踪与滞后审计 — 零基础学习指南

> 这份文档解释我们在 Relax 仓库完成的第一个完整功能（PR [#669](https://github.com/redai-studio/Relax/pull/669)，任务编号 No.15）。
> 读完你可以理解：① 大模型 RL 训练的基本流程；② 异步训练为什么会引入"数据新鲜度"问题；
> ③ 这个功能是如何设计的；④ 它是如何从一份任务书变成一个通过 CI 的 PR 的完整过程。

---

## 第一部分：背景知识（先看懂问题）

### 1.1 RL 训练在做什么

大模型强化学习（RL post-training）的训练循环是一个不断重复的两阶段循环：

```
        ┌─────────────────────────────────────────────┐
        │                                             │
        ▼                                             │
  ┌───────────┐      生成的回答（文本/token）     ┌───────────┐
  │  Rollout   │ ──────────────────────────────▶ │  Training  │
  │ (推理引擎)  │                                 │ (训练后端)  │
  │  生成样本   │ ◀────────────────────────────── │  更新参数   │
  └───────────┘      更新后的模型权重            └───────────┘
```

- **Rollout（生成）**：推理引擎（Relax 里用 SGLang）拿着当前模型权重，让 Agent 去回答问题、调用工具、完成多轮对话，产出一批"样本"。
- **Training（训练）**：训练后端（Relax 里用 Megatron-LM）拿这批样本计算奖励、更新模型权重，产生**新版本**的权重。
- 权重每更新一次，版本号 +1：v1 → v2 → v3……训练循环越跑越快。

同步模式下这两个阶段轮流进行，一切简单。但为了 GPU 利用率，现代框架用**异步模式**：生成和训练同时进行，互不等待。

### 1.2 异步带来的问题：你用的权重是几点的？

异步模式下会同时发生两件事：

1. **生成跨越多次权重更新**。一个 Agent 任务可能要跑几分钟（多轮对话、等待工具返回）。这期间训练侧可能已经更新了 3 次权重。于是这条样本的不同部分，是用**不同版本**的权重生成的——开头是 v1 生成的，中间工具等待后是 v3 生成的。
2. **样本生成完后还要排队**。生成完成的样本不会立刻被训练消费，可能要等当前训练 step 结束。等到真正参与训练时，权重可能又前进了几个版本。

这就是**滞后（staleness）**：训练时用的数据，是用多"老"的权重生成的。

这个问题为什么重要？如果滞后失控，训练等效于在用过期经验学习，可能拖慢收敛甚至破坏训练稳定性。但**没有任何工具能回答"这个样本的滞后到底有多大"**——这就是任务 No.15 要补的缺口。

### 1.3 一个具体例子（整个功能都围绕它展开）

想象一个 Agent 在做数学题，中途要调用计算器工具：

```
时间轴  ──────────────────────────────────────────────▶

权重版本   v1        v2         v3              v4    v5
           │         │          │               │     │
生成动作   ├──第1轮──┤~~~等工具~~~├──第2轮──┤     │
           │  2个token  (权重在等    │ 3个token │   │
           │  用v1生成   待期间更新   │ 用v3生成  │   │
           │            了两次)      │          │   │
                                        ↓
                              生成完成，样本进入队列
                                                     ↓
                                              训练消费这个样本
                                              （此时权重已是 v5）
```

理想情况下我们想知道：

- 第 1 轮的 token 来自 v1，第 2 轮来自 v3 → **生成期跨度 = v3 − v1 = 2**
- 消费时权重是 v5 → 最老的部分滞后 = v5 − v1 = **4**，最新的滞后 = v5 − v3 = **2**
- 生成完成时是 v3，消费时是 v5 → 生成后干等了 **2** 个版本（"等待滞后"）

任务 No.15 的验收标准（原文见 `/home/nianliu/code/xhs/task.txt`）要求：正确覆盖多轮生成、中断恢复、版本缺失等场景；token 区间必须只对应**成功提交**的生成内容；未知版本显式呈现而不猜测；提供能追溯到具体会话/轮次/片段的诊断报告。

---

## 第二部分：功能设计（我们造了什么）

### 2.1 核心数据结构：WeightVersionSpan

新类型（`relax/utils/types.py`），一个 span 记录"一次生成调用产出的 token 区间 + 当时引擎的权重版本"：

```python
@dataclass(frozen=True)
class WeightVersionSpan:
    version: str | None   # 生成时引擎权重版本；None = 引擎没上报（未知）
    token_start: int      # token 区间起点
    token_end: int        # token 区间终点（不含）
    attempt_seq: int      # 第几次生成调用（区分中断重试）
```

设计上有三个关键决策，都来自验收标准：

| 决策 | 为什么 |
|---|---|
| **未知版本显式记 None**，绝不猜成 0 或最新版 | 猜测会让滞后统计看起来"正常"而掩盖数据质量问题。宁可报告缺失率，也不编造数字 |
| **span 只在生成 attempt 成功提交时记录** | 被取消/替换的片段从不进入任何数据流，保证 token 区间与实际参与训练的内容严格对应 |
| **版本号用 actor 的发布序号**（单调递增 int） | 生成侧和消费侧必须用同一套序号才能算"差了几个版本" |

### 2.2 数据流全景

```
【生成侧】                                    【训练侧】
SGLang 引擎返回 meta_info.weight_version          Megatron actor
      │                                             │
      ▼                                             ▼
service.py 在每次 generate attempt 边界         train_hooks.py 写训练记录时
采集 span（token_start/end + version）          打上 consumed_weight_version
      │                                             │
      ▼                                             ▼
MsgNode → Sample.weight_version_spans          train/*.jsonl 流
      │                                             │
      ▼                                             │
trajectories/*.jsonl 流                          │
      │                                             │
      └──────────────┬──────────────────────────────┘
                     ▼ 按 sample_export_id join
        version_audit.py（离线 CLI）
                     ▼
        审计报告：汇总指标 + 样本级明细
```

两个流的分工是个重要的架构决策。设计时我们担心 `Sample` 对象经过 TransferQueue（训练数据传输队列）序列化时 span 字段会被裁剪掉，于是先跑了一个**序列化探针**验证。探针发现 Sample 根本不经过 TransferQueue，于是采用了设计文档里预留的方案：**span 明细写进 trajectory 流（生成侧落盘），训练流只写消费时刻的版本号，离线工具把两个流按 `sample_export_id` join 起来算滞后**。两个时刻各自落盘，时序天然准确。

### 2.3 指标口径（最容易混淆的部分）

| 指标 | 计算 | 含义 |
|---|---|---|
| 生成期跨度 `generation_span` | max(V) − min(V) | 生成过程中跨越了几次权重发布（工具等待导致的） |
| 消费滞后（oldest） | current − min(V) | 最老的 token 落后多少版本 |
| 消费滞后（newest） | current − max(V) | 最新的 token 落后多少版本 |
| token 加权滞后 | Σ((current−v)×len)/Σlen | 按各 span 的 token 数加权平均的滞后 |
| 等待滞后 | = newest_lag | 生成完成后干等老化的部分 |
| 缺失率 ×3 | span 级 / token 级 / 样本级 | 版本信息缺失的占比 |

**生成期跨度大 ≠ 数据过期**——它可能只是 Agent 等工具太久了，这是正常的；**等待滞后大**才是真正值得警惕的信号（样本生成完长期没人消费）。把两者分开呈现是这个功能的核心价值之一。

### 2.4 使用方式

对已产出的观测目录离线运行（纯读取，不影响训练）：

```bash
python -m relax.utils.agentic_obs.version_audit <run_dir> [--session S] [--missing-only] [--jsonl]
```

用上面 1.3 的例子，输出是：

```json
{
  "oldest_lag_mean": 4.0,
  "newest_lag_mean": 2.0,
  "token_weighted_lag_mean": 2.8,
  "generation_span_mean": 2.0,
  ...
}
```

```text
sample=1001 session=sess-1 turn=1 attempt=0 tokens=[0,2) version=1 age=4
sample=1001 session=sess-1 turn=2 attempt=0 tokens=[0,3) version=3 age=2
```

每一行都能追溯到：哪个样本 → 哪个会话 → 哪一轮对话 → 哪次生成调用 → 哪段 token → 来自哪个版本 → 消费时多老。

---

## 第三部分：开发全过程（这个功能是怎么做出来的）

### 3.1 流程总览

整个开发走了这样一条路径，每一步都有产物留在仓库里：

```
任务书(task.txt No.15)
  → ① 设计 spec（docs/superpowers/specs/…-design.md，与用户逐条确认 8 个决策点）
  → ② 实施计划（docs/superpowers/plans/…，拆成 8 个任务 0-8）
  → ③ 逐任务实现 + 双阶段评审（spec 合规 + 代码质量）
  → ④ 最终代码评审（APPROVED）
  → ⑤ fork 发布 → rebase 上游 → 创建 PR #669
  → ⑥ CI 两项失败 → 定位修复 → CI 全绿
  → ⑦ 评审进行中（见 3.5 现状）
```

### 3.2 设计阶段的要点

动手写代码之前，设计 spec 先和用户确认了 8 个关键决策（目标仓库、记录粒度、版本号体系、未知版本处理……），见 spec §2 的决策表。这一步的价值：**后面所有实现争议都可以回溯到这张表**，避免了边写边纠结。

另一个体现"设计服务于实现"的例子是 TQ 序列化风险：设计文档明确写了"实现前先跑探针，探针失败就启用 fallback 方案，判定以探针结果为准"（spec §10.1）——不在设计层拍脑袋，用实验定方案。

### 3.3 实现阶段的节奏

20 个 commit 严格按依赖顺序推进，每个 commit 都带测试：

1. **数据结构先行**（`WeightVersionSpan` 类型 + 四处结构扩展）——纯数据，先写单测；
2. **生成侧采集**（service.py 的 attempt 边界、abort 恢复保留、取消清理丢弃）；
3. **序列化落盘**（trajectory 流 schema 3.0.0 → 3.1.0）；
4. **训练侧打点**（train_hooks 写 `consumed_weight_version`，schema → 3.2.0）；
5. **离线工具**（version_audit.py 核心统计 → CLI join → 加固：容忍 JSONL 撕裂尾行、overflow 分片排序、零除保护）；
6. **验收场景 + 文档**（可复现场景测试、报告样例、zh/en 用户文档）。

### 3.4 发布与 CI：两次真实故障的排查

发布过程踩了两个坑，排查过程本身就是很好的学习材料：

**坑 1：PAT 权限拒绝。** 第一次 push fork 被拒——分支基于旧版 main，树里带着过期的 `.github/workflows/` 文件，而我们的 GitHub token 没有 `workflow` scope。解法不是去申请权限，而是 **rebase 到最新 main**：我们的分支从不改 `.github/`，rebase 后树里的 workflow 文件和上游一致，冲突自然消失。过程中还解决了 3 处 rebase 冲突（上游同时演进了 schema 和文档）。

**坑 2：CI 两项失败。** PR 创建后 CI 报了两类错误，但 job 日志因权限拉不下来，最终从 PR 评论区 bot 留下的加密评论里解码出了失败详情：

- **Pre-commit 失败**：docformatter 格式门禁对 3 个文件的 docstring 有意见（行宽超 79）。本机用 Python 3.10 venv 复现了完全一致的 diff，逐文件修复。
- **CPU 单测 6 个失败**：根因是我们在 `train()` 函数签名上加了 `consumed_weight_version` 关键字参数，但**两组既有测试的 mock 期望没跟上**——`assert_called_once_with` 少了这个参数；另一组测试用 AST 技术提取源码函数来绕开 megatron 依赖，它的测试替身没绑定新加的 `_consumed_weight_version` 方法。修复都很小（补参数 + 按 AST 模式绑定 helper），但教训很典型：**改函数签名时，要全局搜索所有调用点和 mock 断言**。

修复提交 `7b9fa76` push 后，13 个 CI 检查全绿。

### 3.5 分支修改明细

"分支到底改了哪些文件、64 个 commit 怎么归并、评审反馈如何闭环"——按数据流组织的完整清单见：

- `weight-version-tracking-branch-changes.md`（工作区根目录，2026-12-08 更新，CI 全绿状态）

### 3.6 历史状态存档（截至 2026-11-17）

CI 全绿，但评审有了新反馈，PR 还不能合并（此节为历史存档，最新状态见上面的 3.5 与分支修改文档）：

**维护者 SigureMo 提出_CHANGES_REQUESTED_，3 条：**

1. `docs/superpowers/plans/` 下的内部开发过程文档不该提交进 PR（"这提交的是什么？"）——需要移出 PR；
2. `test_version_audit.py` 注释必须全英文（仓库规范）；
3. 下面 4 个 P2 技术意见未解决。

**AI reviewer 提出的 4 个 P2 技术意见（均未解决）：**

| # | 问题 | 一句话概括 |
|---|---|---|
| F1 | 统计总体混入未消费样本 | 没有训练消费证据的导出也进了 `sample_count` 和缺失率，应只统计真正进入训练的 |
| F2 | 丢了训练 mask | token 加权滞后按全部生成 token 计权，但被 mask 清零的 token 实际不参与训练 |
| F3 | DCS 版本号是"尝试计数"不是"成功发布序号" | 失败的同步也会让计数 +1，导致消费年龄虚高 |
| F4 | span 展平坐标偏移错误 | `build_sample` 展平 span 时没加 `response_start`，坐标对不上 mask 里的真实位置 |

下一步就是逐条处理这些意见（F4 有 reviewer 给出的现成修法），然后重新请求 review。

---

## 第四部分：仓库导航（想深入看代码）

| 想看什么 | 去哪里 |
|---|---|
| 任务书原文 | `/home/nianliu/code/xhs/task.txt` |
| 设计 spec（8 决策点、指标口径定义） | `docs/superpowers/specs/2026-11-10-weight-version-tracking-design.md` |
| 实施计划（8 任务拆解） | `docs/superpowers/plans/2026-11-10-weight-version-tracking.md` |
| 用户文档（指标表 + CLI 用法） | `docs/zh/guide/weight-version-audit.md` |
| 报告样例（1.3 例子的真实输出） | `docs/superpowers/examples/weight-version-audit-report.md` |
| 核心类型 | `relax/utils/types.py` 的 `WeightVersionSpan` / `Sample.weight_version_spans` |
| 生成侧采集 | `relax/agentic/session/service.py`（attempt 边界） |
| 训练侧打点 | `relax/utils/agentic_obs/train_hooks.py`、`relax/backends/megatron/actor.py` |
| 离线审计 CLI | `relax/utils/agentic_obs/version_audit.py` |
| 验收场景测试 | `tests/cpu/test_weight_version_scenarios.py` |
| 上游参考实现 | radixark/miles PR #1891、#3334 |

---

## 附：这次开发沉淀的可复用经验

1. **先设计后编码**：8 个决策点确认 + 风险探针前置，让实现阶段没有方案层面的反复。
2. **数据流分侧落盘**：生成侧写明细、训练侧写时刻、离线 join——比强行在一条链路上传递全量数据更稳。
3. **缺失数据显式呈现**：未知版本宁可报缺失率也不猜测，这是统计工具可信度的基础。
4. **改函数签名要搜全部 mock**：CI 的 6 个失败全是 mock 期望滞后，本地测试通过不等于没破坏别人（本机缺 megatron，那两组测试根本没跑）。
5. **格式化工具进 pre-commit**：docformatter/mdformat 这类门禁要在提交前本地跑，否则 CI 必挂。
