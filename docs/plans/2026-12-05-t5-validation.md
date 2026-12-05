# T5 多来源 HCCL 验证与复核

日期：2026-12-05。状态：**R1 已修复；隔离 CPU 专项通过，实机模型验证待完成**。

## 固定版本与范围

- 分支：`up-ref/t5-multi-source-broadcast`。
- 最新同步的 Ascend main：`b9390f29a9116a35d667fdfd159b386aa7ccd334`。
- vLLM verified main：`65ada0c40e18d1100deee9c3deb351326a309e82`。
- vLLM tag：`v0.34.0` / `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`。
- 复用公共 ownership 规划、worker payload 编码和发送循环；本地保留 HCCL 初始化异常退出、NPU 数据面和旧 packed wire 参数。
- 支持稀疏 trainer rank 映射、按来源发送或丢弃接收，metadata 按 `(model, src)` 隔离；默认来源仍为 0。

## 已有实现与接续范围

[Ascend #20419](https://github.com/vllm-project/vllm-ascend/pull/20419) 已有同题 Draft（head `a9360e37e033d07070c9759728c87496a20acb94`），原参考清单漏列。本分支用于当前 main/tag 对齐和验证，不新建同题上游 PR。

复用了该 PR 的两来源/两 worker 数值传输与四卡冷启动对照思路；按当前 packed 协议、stream 生命周期、公共测试目录和逻辑/物理设备映射更新。旧版 adapter 不带入当前仅需 main/v0.34.0 的分支；作者历史测试与本次结果分开记录。

## 本次实际验证

| 检查 | 结果 | 边界 |
| --- | --- | --- |
| 配套 main 专项 CPU | 70 passed | 实际 engine、send loop、packed helper；设备/导入边界 mock |
| v0.34.0 专项 CPU | 70 passed | 同上 |
| R1 修复前回归 | 1 failed、49 passed | endpoint 失败等待 RPC 的场景能检出原问题 |
| 两来源、两 worker 数值传输 | 两套配套的 packed/unpacked 均通过 | 混合 dtype、标量、跨 chunk、二轮改值及 metadata 复用 |
| ownership 拒绝行为 | 与上游一致 | 所有 trainer rank 在 rendezvous 前拒绝无效 ownership |
| Ruff、Markdown、拼写 | 通过 | format.sh ci 中相应 hooks |
| 完整 bash format.sh ci | 未全绿 | Windows 无 /bin/bash、shellcheck，clang-format 运行失败，两个 python3 hook 不可用 |
| NPU 模型四路与性能 | 待执行 | 不将隔离 CPU 结果作为模型验收 |

CPU 专项使用 Python 3.12.16、PyTorch `2.10.0+cpu`、pytest 8.4.2，加载固定 upstream base/common/NCCL engine/factory/packed 及实际 Ascend 引擎和 packed helpers。配置/平台/reload 导入边界、设备执行、stream/event 和原生 collective 使用 shim/mock；这是源码隔离运行，不是完整安装环境中的仓库 UT。

并发数值回归保留实际调度、发送、接收、丢弃和打包解包；CPU 模拟 collective 检查每个参与方的来源、shape、dtype 和数值。每个线程代表一个独立设备，使用独立设备编号和 thread-local stream，以保留 packed helper 的按设备互斥约束。

## R1：初始化异常退出修复

此前继承 `trainer_init` 会进入配套 `nccl_common.run_trainer_rendezvous` 的线程池上下文。endpoint 报错后仍等待 worker RPC，外层清理无法执行。固定函数体故障注入中，endpoint 立即报错仍等待 0.4 秒 RPC 后才返回，实测传播耗时 0.401 秒。

用户已确认继续开发。两套配套和最新 upstream main 均未提供 rendezvous hook，因此在 `hccl_engine.py:241` 保留本地初始化与 `executor.shutdown(wait=False)`，复用 `_broadcast_plan`、payload hook 和 `_manifest`。初始化 ownership 校验需局部镜像上游，通过对照行为回归防止放宽约束。

新增事件回归阻塞 worker RPC，验证 endpoint 错误在释放 RPC 之前返回、原异常保留、已建立通信组关闭；另覆盖 worker RPC 自身失败。测试在旧原型上失败，在修复后的两套配套上通过。

`wait=False` 不会杀死 RPC 线程，也不保证进程退出或原生 `close()` 有界；完整有界清理与重启由 T9 验证。

English: The local HCCL initialization path now releases the caller after endpoint failure without joining the blocked worker-init RPC. Ownership planning and payload encoding remain upstream. This does not guarantee bounded process exit or native communicator cleanup.

## 对抗式复核覆盖

生产路径均相对于 `vllm_ascend/distributed/weight_transfer/`，测试位于 `tests/ut/distributed/weight_transfer/`。

| 视角 | 定位与证据 | 结论边界 |
| --- | --- | --- |
| 安全 | `hccl_engine.py:63`、`:86` 的 src 类型/范围、初始化 rank 布局验证及对应拒绝用例 | 非整数、布尔、负值和越界来源在 native collective 前拒绝；HTTP 权限未改变 |
| 性能 | `hccl_engine.py:241`、`:337`、`:364` | 初始化检查不进入每轮热路径；组内成员按 collective 约束消费其他来源。无实机性能结论 |
| 边界 | `test_hccl_engine.py` 的 ownership 对照与 DP 偏移用例；`test_hccl_multi_source.py` 数值回归 | 混合 dtype/标量、二轮不同值有断言，不替代模型验证 |
| 时序 | `test_hccl_engine.py` 的事件阻塞 init 回归与并发数值回归 | R1 已通过；真实 NPU stream 和 native communicator 仍待验证 |

## 容器与设备约束

远端只在 `lch-main-wt-research` 容器内操作，临时检出和日志放 `/tmp/wt-research-20261205`（已确认是容器 overlay）。不修改已有 `/vllm-workspace` checkout、不写宿主机挂载目录；模型资产只读。

容器原始源码：Ascend `b3e383e76b5e3d697ef419795a26778206099ec7`，vLLM tag `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`。验证须指向本分支最新提交。已确认 `ASCEND_RT_VISIBLE_DEVICES=12,13,14,15` 时框架可见设备数为 4。每次实测前检查占用；发现冲突先停测并询问用户。

四卡专项命令（需准备本分支源码和依赖）：

```bash
ASCEND_RT_VISIBLE_DEVICES=12,13,14,15 VLLM_TEST_MODEL=/mnt/weight/Qwen3-0.6B \
pytest -sv tests/e2e/pull_request/four_card/rlhf/test_hccl_multi_source.py
```

训练来源使用父进程逻辑卡 2、3（物理 14、15），TP2 server 使用逻辑卡 0、1（物理 12、13）。通过公共 `server_visible_devices` 解析子进程物理可见性。

专项用例保留 packed/unpacked，完整执行 A→B→A、每个 payload 独立冷启动对照，所有来源完成后才恢复调度。未实测和 skip 不计通过。合入前仍须补最新代码的本地 IPC/HCCL × packed/unpacked、两仓 SHA、配套、模型、命令与日志。
