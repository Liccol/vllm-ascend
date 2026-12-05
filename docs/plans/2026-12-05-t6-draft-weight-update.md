# T6 草稿模型更新与热点模型 Implementation Plan

> 执行说明：在本任务独立分支按顺序实施与验证；尚未满足的依赖先做原型，不标为交付。

**Goal:** 补齐 IPC 草稿适配与 target/draft 独立、交替、多轮更新验证。

**Architecture:** 复用配套 vLLM 公共控制面、加载语义和扩展点，只在 Ascend 设备/模型边界做必要适配。独立分支从同一上游 main 建立，依赖任务通过明确提交衔接。

**Tech Stack:** Python、PyTorch/torch_npu、vLLM、HCCL/NPU IPC、pytest。

---

## 固定基线与状态

- 分支：`up-ref/t6-draft-weight-update`
- Ascend 上游 main：`f5a95d4200fbd63e7b2724a4f48d0a419c2f9464`。
- 配套 vLLM main：`65ada0c40e18d1100deee9c3deb351326a309e82`，来自 `.github/vllm-main-verified.commit`。
- 配套 tag：`v0.34.0`（`62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`），来自 `.github/vllm-release-tag.commit`。
- 参考文档：`Liccol/ref-doc@8b8c0a500e355328ed5c0b0e48d53fc693f2ca9f` 的 2026-12-05 短期清单。
- 启动状态：复用在途 IPC/模型修复，先形成实际模型验证矩阵。实施计划不是测试通过记录。

## 上游核对（2026-12-05 GitHub API）

| PR | 状态 | 固定 head |
| --- | --- | --- |
| [vllm-ascend#20205](https://github.com/vllm-project/vllm-ascend/pull/20205) | Merged | `0d857606bc242176da97ffb8222e75d8156e1869` |
| [vllm-ascend#20130](https://github.com/vllm-project/vllm-ascend/pull/20130) | Open Draft | `106bdfebe1c974d60a407bf3a8c2b985ee49bf76` |
| [vllm-ascend#24307](https://github.com/vllm-project/vllm-ascend/pull/24307) | open | `d08568d703eb5e095bd66db018e42ef88e119d90` |
| [vllm-ascend#23930](https://github.com/vllm-project/vllm-ascend/pull/23930) | open | `4767ac89e2bbb3b7d792240a15dbeb4a11820999` |

实施前再次核对 head、merge 状态和 open PR；有同题 PR 时复用或协同，不新建重复的上游 PR。

## 生产与测试归属

- `vllm_ascend/distributed/weight_transfer/npu_ipc_engine.py`
- `vllm_ascend/worker/worker.py`
- `tests/e2e/common/rlhf/weight_transfer/hccl.py`
- `tests/e2e/common/rlhf/weight_transfer/npu_ipc.py`
- `tests/e2e/pull_request/two_card/rlhf/weight_transfer/hccl/test_qwen_hccl.py`

## 实施步骤

### Step 1

核对 #20130 的 IPC 改动和 #24307/#23930 的模型与测试修复，避免复制已有 PR。

### Step 2

先用已存在 Qwen MTP/EAGLE 配置验证，再按本地可用热点模型扩展 GLM/DeepSeek；PP>1、NZ 单独声明。

### Step 3

为 target-only、draft-only、交替更新和共享 embedding/lm_head 设计不同 payload 的冷参考。

### Step 4

补 IPC producer/importer 生命周期与 draft 模型绑定，完整性校验推迟到 finish。

### Step 5

覆盖 HCCL/IPC × packed/unpacked、A→B→A、eager/原图回放；skip 与未测逐项列出。

## 验证命令与预期

在各自固定 vLLM 配套的已准备环境中运行：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -q tests/ut/distributed/weight_transfer tests/ut/worker/test_worker_weight_checker.py
bash format.sh ci
```

先跑本任务相关 UT；若新增失败、生命周期风险或依赖变化，再扩大验证。预期为无失败；缺依赖导致 collection 失败不得计为通过。
上面是公共基线命令；T7 使用 checker 用例，T8 另跑 `tests/ut/lora/test_lora.py`，T3/T4 在依赖后端落地后补相应专项测试。

NPU 实机公共回归入口（不把 skip 算通过）：

```bash
pytest -sv tests/e2e/pull_request/two_card/rlhf/weight_transfer/hccl/test_qwen_hccl.py
pytest -sv tests/e2e/pull_request/two_card/rlhf/weight_transfer/ipc/test_qwen_ipc.py
```

专项出口：每个已声明模型的四路矩阵与冷启动对照通过；不把 disk reload 或 target-only 通过当作 draft 验收。

## 合入前证据（待执行）

- 最新任务分支 SHA、两套 vLLM SHA/tag、硬件/CANN/torch_npu、模型规模与并行布局。
- 本地 IPC/HCCL × packed/unpacked 的命令、完整日志与实际结果；未测/skip 单独记录。
- 必要时 A→B→A、冷启动对照、原图回放、地址/stride/NZ 存储不变量。
- 故障注入：不完整权重不恢复推理，清理与重建有界。
- LoadPlan 任务补总耗时、暂停时间、峰值内存和 direct/fallback 比例，无数据不宣称收益。
- 代码检查、本地 UT、作者报告、CI 与实机结果分开记录。
- 权重更新 PR 简介/评论明确写出最新代码的本地四路模型测试后，才能进入合入流程。
- 用户可见修改按 `release_notes/README.md` 添加 fragment；正式 PR 前遵守仓库模板、DCO、重复工作检查。

## 当前验证记录

- 已拉取并固定上游 main；两套 vLLM checkout 已建立。
- 相关 PR 状态和 head 已通过 GitHub API 核对。
- 本计划初始化时没有功能实测结果；两台内网 NPU 机器 SSH 连接超时。
