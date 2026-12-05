# T1 HCCL LoadPlan Implementation Plan

> 执行说明：在本任务独立分支按顺序实施与验证；尚未满足的依赖先做原型，不标为交付。

**Goal:** 在普通 HCCL 接收路径复用公共计划加载，并保留 loader fallback。

**Architecture:** 复用配套 vLLM 公共控制面、加载语义和扩展点，只在 Ascend 设备/模型边界做必要适配。独立分支从同一上游 main 建立，依赖任务通过明确提交衔接。

**Tech Stack:** Python、PyTorch/torch_npu、vLLM、HCCL/NPU IPC、pytest。

---

## 固定基线与状态

- 分支：`up-ref/t1-hccl-load-plan`
- Ascend 上游 main：`f5a95d4200fbd63e7b2724a4f48d0a419c2f9464`。
- 配套 vLLM main：`65ada0c40e18d1100deee9c3deb351326a309e82`，来自 `.github/vllm-main-verified.commit`。
- 配套 tag：`v0.34.0`（`62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`），来自 `.github/vllm-release-tag.commit`。
- 参考文档：`Liccol/ref-doc@8b8c0a500e355328ed5c0b0e48d53fc693f2ca9f` 的 2026-12-05 短期清单。
- 启动状态：可实施，默认关闭；性能验收后决定启用范围。实施计划不是测试通过记录。

## 上游核对（2026-12-05 GitHub API）

| PR | 状态 | 固定 head |
| --- | --- | --- |
| [vllm#65235](https://github.com/vllm-project/vllm/pull/65235) | Merged | `99f30cb0ff3bf1121b9c6a4b0c83459f22039f1d` |
| [vllm#67836](https://github.com/vllm-project/vllm/pull/67836) | Merged | `7bbb499749e7aaadbab1d1ac644b156bf490e867` |

实施前再次核对 head、merge 状态和 open PR；有同题 PR 时复用或协同，不新建重复的上游 PR。

## 生产与测试归属

- `vllm_ascend/distributed/weight_transfer/hccl_engine.py`
- `vllm_ascend/distributed/weight_transfer/hccl_common.py`
- `tests/ut/distributed/weight_transfer/test_hccl_engine.py`

## 实施步骤

### Step 1

核对两套配套的 check_plannable / plan_loads / load_planned 和 init metadata；优先继承 start/finish 生命周期。

### Step 2

补失败测试：计划只在 target 的首次 start_reload 后建立；重初始化清空旧 manifest/plan；draft 不复用 target 计划。

### Step 3

初始化时记录并检查 metadata；receive 选择 load_planned 或 model.load_weights，禁止重写 tensor 分片器。

### Step 4

分别覆盖直接写入、copy-time cast、loader fallback、metadata 变更及规划失败后完整重传。

### Step 5

Qwen dense 再 MoE 做基线对比：更新总耗时、暂停时间、峰值 NPU 内存；普通 broadcast 不宣称减少通信量。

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

专项出口：use_load_plan=False 行为保持；True 时 direct/cast/fallback 均对照冷启动；缓存不跨模型或重初始化。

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
