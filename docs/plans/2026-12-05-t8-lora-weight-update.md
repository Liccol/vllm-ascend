# T8 LoRA 权重更新 Implementation Plan

> 执行说明：在本任务独立分支按顺序实施与验证；尚未满足的依赖先做原型，不标为交付。

**Goal:** 验证 NPU 上在线 adapter 替换、版本与 prefix-cache 失效语义。

**Architecture:** 复用配套 vLLM 公共控制面、加载语义和扩展点，只在 Ascend 设备/模型边界做必要适配。独立分支从同一上游 main 建立，依赖任务通过明确提交衔接。

**Tech Stack:** Python、PyTorch/torch_npu、vLLM、HCCL/NPU IPC、pytest。

---

## 固定基线与状态

- 分支：`up-ref/t8-lora-weight-update`
- Ascend 上游 main：`f5a95d4200fbd63e7b2724a4f48d0a419c2f9464`。
- 配套 vLLM main：`65ada0c40e18d1100deee9c3deb351326a309e82`，来自 `.github/vllm-main-verified.commit`。
- 配套 tag：`v0.34.0`（`62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`），来自 `.github/vllm-release-tag.commit`。
- 参考文档：`Liccol/ref-doc@8b8c0a500e355328ed5c0b0e48d53fc693f2ca9f` 的 2026-12-05 短期清单。
- 启动状态：先选 HTTP 入口做原型；不依赖未合入接口上线。实施计划不是测试通过记录。

## 上游核对（2026-12-05 GitHub API）

| PR | 状态 | 固定 head |
| --- | --- | --- |
| [vllm#71668](https://github.com/vllm-project/vllm/pull/71668) | Open Draft | `f06427da4ca3ea1b020804909facedb6255bcb8b` |
| [vllm#71669](https://github.com/vllm-project/vllm/pull/71669) | open | `8f3e875baaefc8e959496a98d69760a0cdc68535` |
| [vllm#70813](https://github.com/vllm-project/vllm/pull/70813) | Open Draft | `676a60ea405d16aeb73d0e484cbc0dbade04ab6b` |
| [vllm#70830](https://github.com/vllm-project/vllm/pull/70830) | open | `6c5bc034e8b86a674f5cb9ea331b9e249865652a` |

实施前再次核对 head、merge 状态和 open PR；有同题 PR 时复用或协同，不新建重复的上游 PR。

## 生产与测试归属

- `vllm_ascend/lora/ (核对现有 adapter runner/manager)`
- `tests/ut/lora/test_lora.py`
- `tests/e2e/pull_request/one_card/test_lora_weight_update.py (原型测试，按目录规则落位)`

## 实施步骤

### Step 1

先对比统一 HTTP 与 IPC 方案；HTTP 作为最小入口减少 handle 生命周期变量，固定 #71668/#71669 head。

### Step 2

确认现有 NPU LoRA 推理正确性和 adapter storage 消费位置；不另建与上游竞争的更新 API。

### Step 3

同名 adapter A→B→A 更新，校验版本和生成结果；保持 base 权重不变。

### Step 4

验证 prefix cache key 含 adapter 版本或按上游契约失效；注入损坏 payload 和加载失败。

### Step 5

在配套 main/tag 分别列出原生支持、需实验 head、未支持的范围；接口合入后再提交稳定适配。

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

专项出口：最小实机结果、同名多轮替换、缓存失效及失败处理有证据；LoRA 推理正确不等于更新通过。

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
