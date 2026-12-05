# T5 最新配套原型验证与复核

日期：2026-12-05。当前状态：**开发原型，存在一项已确认时序回归，未进入合入流程**。

## 范围与基线

- Ascend 基线：`f5a95d4200fbd63e7b2724a4f48d0a419c2f9464`。
- vLLM verified main：`65ada0c40e18d1100deee9c3deb351326a309e82`。
- vLLM tag：`v0.34.0` / `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`。
- 原型保留默认来源 0，透传 trainer rank，复用公共 owner/group-rank 规划；HCCL 数据面支持按来源发送和丢弃接收，worker metadata 按 `(model, src)` 隔离。
- 未改变 IPC、M2N、LoadPlan、模型加载器或生产配置；本分支不是这些能力的交付证据。

## 重复工作核对

补充 GitHub 搜索发现 [Ascend #20419](https://github.com/vllm-project/vllm-ascend/pull/20419)（Annarine，Open Draft，head `a9360e37e033d07070c9759728c87496a20acb94`）已经实现同题方案。

该 PR 有旧版/新版两套 trainer adapter、示例、CPU 协议测试和四卡 E2E，原参考文档未列出它。本分支仅作为当前 main/tag 的接续对齐与验证，不新建同题上游 PR。其作者报告的测试不计入本次实测；它自身也明确缺少 NPU 验收。

## 实际验证

| 检查 | 结果 | 边界 |
| --- | --- | --- |
| 配套 main 专项 CPU 用例 | 48 passed | 源码隔离加载，设备 mock |
| v0.34.0 专项 CPU 用例 | 48 passed | 源码隔离加载，设备 mock |
| 同组用例运行在未修改 Ascend 源码 | 11 failed、37 passed | 确认新增覆盖能检出原始缺口 |
| Ruff check / format | 通过 | 两个改动的 Python 文件 |
| compileall / git diff --check | 通过 | 改动文件 |
| 九项计划 Markdown lint | 通过 | markdownlint-cli 0.45.0，仓库配置 |
| bash format.sh ci | 未通过 | 缺少 pre-commit，完整 hooks 未运行 |
| NPU 模型、性能 | 未运行 | 192.168.13.188 / .190 的 SSH 超时 |

专项运行使用 PyTorch `2.10.0+cpu`、Python 3.12.16、pytest 8.4.2，加载两套 checkout 中未经修改的 upstream base/common/NCCL engine/factory/packed 模块及本分支实际 HCCL engine/packed helper。配置类型、日志、平台、reload 和设备边界使用隔离 shim/mock；不是安装完整 vLLM 后运行仓库全部 UT。

Windows 系统的旧 MSVC runtime 导致初次加载 PyTorch 失败；在测试进程中显式加载机器已有的新 runtime 后执行专项用例，未替换系统 DLL。原型只证明来源路由和生命周期调用行为，未证明原生 HCCL collective、NPU stream 或模型输出正确。

## 对抗式复核

复核期间未继续修改生产实现。以下位置均指当前原型及固定配套。

| 视角 | 核对位置与证据 | 结论边界 |
| --- | --- | --- |
| 安全 | `hccl_engine.py:145-160` 校验来源范围并按模型/来源查 metadata；`test_hccl_engine.py:501` 覆盖越界来源 | 没有新增外部执行入口；不替代 HTTP 身份认证审查 |
| 性能 | `hccl_engine.py:250-296` 只遍历本来源参数；transfer-group 成员按 collective 要求消费其他来源；unpacked 保持同步等待 | 未实测吞吐、内存或暂停时间，不宣称收益 |
| 边界 | `test_hccl_engine.py:415` 覆盖稀疏 trainer ranks 与 gather-only rank；`:473` 覆盖两个来源的二轮 metadata 复用 | CPU mock 测试通过，不替代多进程实机值校验 |
| 时序 | 下述 R1 故障注入及固定配套的 executor 退出语义 | 已确认一项回归，等待确认修复 |

### R1 [P1] endpoint 初始化失败仍等待阻塞的 worker RPC

**位置**：本分支 `vllm_ascend/distributed/weight_transfer/hccl_engine.py:192` 删除本地 `trainer_init` 覆写后继承上游；配套 [nccl_engine.py:526](https://github.com/vllm-project/vllm/blob/65ada0c40e18d1100deee9c3deb351326a309e82/vllm/distributed/weight_transfer/nccl_engine.py#L526) 调用 [nccl_common.py:168](https://github.com/vllm-project/vllm/blob/65ada0c40e18d1100deee9c3deb351326a309e82/vllm/distributed/weight_transfer/nccl_common.py#L168) 的线程池上下文。

**触发条件**：worker init RPC 已进入等待，trainer endpoint 初始化抛异常。线程池上下文退出会等待 RPC 线程结束，外层 `engine.shutdown()` 也必须等 helper 返回后才能执行。

**影响**：本来能够立即上报的初始化错误被远端 RPC 的等待拖住；RPC 不返回时初始化错误路径也无法结束。原始 Ascend 基线 `hccl_engine.py:274` 明确使用 `executor.shutdown(wait=False)`，因此这不是仅继承来的既有 Ascend 行为。

**实验证据**：从固定配套 AST 提取 `run_trainer_rendezvous` 原函数体，令 worker 函数先发出 entered 事件再阻塞 0.4 秒，endpoint 等事件后立即抛错。错误传播耗时实测 **0.401 秒**，验证异常路径等待 worker。更长等待按相同退出语义延长，不需要真实 NPU 才能触发。

**误报反驳**：若 worker RPC 总能在 endpoint 失败时立即结束，这一等待无影响。但调用的 client 协议没有保证这种联动取消，故障注入也证明等待发生；现有 Ascend 非等待退出分支进一步证明这是本次改变。该反驳不成立，保留 R1。

**修改方向**：保留 Ascend 的非等待退出语义并复用 ownership/group-rank 规划；或在配套支持可覆写 rendezvous hook 后使用该扩展点。不得通过全局 monkey patch 修改所有后端，也不得声称 `wait=False` 可以终止仍在运行的 RPC 线程；完整有界退出归 T9 验证。

**English**: Inheriting `trainer_init` routes HCCL rendezvous through an executor context that waits for the worker-init RPC even when trainer endpoint initialization raises. A blocked RPC therefore delays error propagation and prevents outer cleanup from running. Preserve the existing non-waiting failure path while reusing upstream ownership planning, or consume an upstream rendezvous extension point.

按用户提供的 AGENTS.md“先报告后修改……输出缺陷清单并等待确认后再改”，R1 未修复；当前分支不得标记可合入。

## 后续门槛

先处理 R1 并与 #20419 对齐，再验证多来源真实数值传输与四路模型回归。合入前必须在 PR 简介或评论中记录最新分支的本地模型 IPC/HCCL × packed/unpacked、两仓 SHA、配套、模型、命令与日志。未运行、跳过和隔离 CPU 用例不能替代该记录。
