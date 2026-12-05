# T5 多训练来源 broadcast Implementation Plan

> 执行说明：在本任务独立分支按顺序实施与验证；尚未满足的依赖先做原型，不标为交付。

**Goal:** 让不同 trainer owner 分别发送权重，并保持默认 rank 0 与非发送 rank 的 gather 参与。

**Architecture:** 复用配套 vLLM 公共控制面、加载语义和扩展点，只在 Ascend 设备/模型边界做必要适配。独立分支从同一上游 main 建立，依赖任务通过明确提交衔接。

**Tech Stack:** Python、PyTorch/torch_npu、vLLM、HCCL/NPU IPC、pytest。

---

## 固定基线与状态

- 分支：`up-ref/t5-multi-source-broadcast`
- Ascend 上游 main：`f5a95d4200fbd63e7b2724a4f48d0a419c2f9464`。
- 配套 vLLM main：`65ada0c40e18d1100deee9c3deb351326a309e82`，来自 `.github/vllm-main-verified.commit`。
- 配套 tag：`v0.34.0`（`62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`），来自 `.github/vllm-release-tag.commit`。
- 参考文档：`Liccol/ref-doc@8b8c0a500e355328ed5c0b0e48d53fc693f2ca9f` 的 2026-12-05 短期清单。
- 启动状态：已建立最新配套原型与专项回归；发现初始化异常等待问题，按先报告后修改的要求等待确认。尚未达到合入条件。

## 上游核对（2026-12-05 GitHub API）

| PR | 状态 | 固定 head |
| --- | --- | --- |
| [vllm#62557](https://github.com/vllm-project/vllm/pull/62557) | Merged | `9a9b2c6b78e3c548543cf0f22357c58983d4138f` |
| [vllm#63256](https://github.com/vllm-project/vllm/pull/63256) | Merged | `737b5a52bcac025754f3ec29aaf567cff5d320c2` |
| [vllm-ascend#20419](https://github.com/vllm-project/vllm-ascend/pull/20419) | Open Draft | `a9360e37e033d07070c9759728c87496a20acb94` |

补充检索发现 #20419 已实现同题功能，原短期清单漏列。本分支用于最新 main/v0.34.0 对齐与验证，不提交第二个同题上游 PR。该 PR 的旧配套兼容层不直接搬入当前两套配套；已有示例和 E2E 应优先复用、更新路径后验证。

实施前再次核对 head、merge 状态和 open PR；有同题 PR 时复用或协同，不新建重复的上游 PR。

## 生产与测试归属

- `vllm_ascend/distributed/weight_transfer/hccl_engine.py`
- `tests/ut/distributed/weight_transfer/test_hccl_engine.py`

## 实施步骤

### Step 1

比较继承 trainer_init + endpoint hook、复制 owner planner、另建 backend 三种方式；选用现成 hooks，避免自建 ownership 协议。

### Step 2

补失败用例：非零 owner、稀疏 trainer rank 到 group rank 映射、多个 owner、无 owner 默认 0、非发送 rank 的 iter_full。

### Step 3

透传 trainer rank；用 upstream trainer_init、_broadcast_plan 和 worker payload hook，NPU 侧只覆写 endpoint/broadcast/discard。

### Step 4

worker 按 (model, src) 缓存 metadata，校验 src 在 trainer 范围内，并把 src 传给 packed/unpacked 数据面。

### Step 5

两套配套分别跑 UT；实机 trainer 多 owner 连续两轮并与冷启动对照，补齐普通四路传输回归。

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

专项出口：非零来源 packed/unpacked 正确；非 owner 的 transfer-group 成员消费并丢弃相同广播；组外 rank 只参与 gather。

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
- 专项 CPU 隔离运行：配套 main 与 v0.34.0 各 48 passed；原始 Ascend 源码在同组测试下为 11 failed、37 passed。
- Ruff check、Ruff format、compileall、git diff --check 通过；九项计划 Markdown lint 通过。
- `bash format.sh ci` 已执行，因缺少 pre-commit 未运行完整 hooks，不计为通过。
- 两台内网 NPU 机器 SSH 连接超时，模型四路实测与性能数据均未产生。
- 详细边界和确认问题见 [专项验证与复核记录](2026-12-05-t5-validation.md)。
