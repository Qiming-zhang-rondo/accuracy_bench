# 让 Agent 调用 Accuracy Bench

模型管理员注册本地检查点和设备，Agent 通过 **MCP 工具**或 **HTTP / OpenAPI** 发起任务。两条入口共用独立的本地服务、同一个队列和同一份真实 CLI 报告。推理时无需启动 vLLM。

## 在推理机上启动

在已配置 PyTorch、Transformers、torch_npu 等推理依赖的容器内操作。控制服务可用单独的 Python 3.11 或 3.12 虚拟环境，`--python` 指向原推理环境的解释器。无需把 NPU 环境升级到 API 服务的依赖版本。

```bash
INFER_PY="$(command -v python3)"
STATE="$HOME/.accuracy_bench"
umask 077
mkdir -p "$STATE"
python3 -m venv "$STATE/api"
"$STATE/api/bin/python" -m pip install -r requirements-agent.txt
cp -n docs/agent_registry.example.json "$STATE/models.json"
```

将 [注册表示例](agent_registry.example.json) 中的绝对路径和设备组换成机器上的值，删除不用的模型和采集现场。示例中的卡数仅用于说明格式。先在容器内配置可见设备，注册表使用进程内的逻辑编号。

- 只有 `quant_model` 和 `devices` 时可运行量化模型生成。配置 `captures` 后可重放指定现场，已经包含最终 token IDs 的采集无需配对 `request`。
- 对照实验还需要 `ref_model`、`ref_devices`、`quant_devices`。两组设备可显式填 `cpu` 来做小模型回归。`rotation_matrix` 可指向受信任的本地旋转文件，仅用于 L1、L2、full。
- 模型目录、模板、Python 代码和权重均需由管理员审核。不要允许调用方写入注册表、任务目录或模型目录。已启动的服务重读模型配置，编辑注册表后应重启服务。

```bash
# 仅首次生成。MCP 进程和 API 进程从同一私有来源读取令牌。
test -s "$STATE/token" || python3 -c 'import secrets; print(secrets.token_hex(32))' > "$STATE/token"
export ACCURACY_BENCH_TOKEN="$(cat "$STATE/token")"
"$STATE/api/bin/python" serve_agent.py --registry "$STATE/models.json" --python "$INFER_PY"
```

服务仅监听 `127.0.0.1:8767`，所有端点都需要 Bearer 令牌。跨机使用已有的 SSH 隧道，例如在客户端执行 `ssh -N -L 8767:127.0.0.1:8767 HOST`，确保服务和 SSH 入口在同一网络命名空间。令牌由双方的密钥管理工具注入，不能写入对话、提交记录或网页。使用 `--port` 改端口时，MCP 端设置对应的 `ACCURACY_BENCH_PORT`。

## 试跑自动选层

在另一个已设置同一访问令牌的终端运行 [自动选层示例](../scripts/agent_diagnose.py)。脚本仅依赖 Python 标准库，逐行输出 JSON。它优先取第一个显著突降层，未命中时取首个跨阈值层。仅在证据可用、对应缓存存在且模型支持 L2 时才追加一次实验。

```bash
python3 scripts/agent_diagnose.py --model v41-flash --chat-template-mode always < badcase.txt
```

输入已经带模板时用 `--chat-template-mode never`。脚本退出或断线不会取消已提交的任务，请保留任务 ID。

## 接入支持 stdio MCP 的 Agent

用安装了 `requirements-agent.txt` 的 Python 启动 [accuracy_mcp.py](../accuracy_mcp.py)。桥接进程无需模型文件或 NPU。客户端需要将 `ACCURACY_BENCH_TOKEN` 传给子进程。下面是支持 `mcpServers` 的客户端配置示例，请替换两个绝对路径。若客户端默认过滤环境变量，按该客户端的密钥配置方式传入。

```json
{
  "mcpServers": {
    "accuracy_bench": {
      "command": "/absolute/path/to/api/bin/python",
      "args": ["/absolute/path/to/accuracy_bench/accuracy_mcp.py"]
    }
  }
}
```

可将下面这段任务说明交给 Agent。

> 调用 list_models，确认注册别名和允许的模式。先 preflight，再 submit_diagnosis 提交一次 L1，开启 activation_profile。记住返回的 id，按 job_status 轮询直至终态。读取 diagnostic_result，核对 valid、limitations、比较口径和 token 数。若首个显著下降层在 cached_layers 内，用同一模型和 parent_id 对该层提交 L2。没有对应缓存时报告缺失，不要换成别的运行。区分输入恢复与各子图恢复，说明仍需什么对照。遇到无效或不确定结果先报告原因，不要归因到权重或框架。不要自动重复提交。

## HTTP 接口

| MCP 工具 | HTTP 路径 | 返回内容 |
|---|---|---|
| `list_models` | GET `/v1/models` | 注册别名、可申请模式、层数、注意力类型、现场别名 |
| `preflight` | POST `/v1/preflight` | 输入、文件、结构与缓存检查，不加载模型、不估算显存 |
| `submit_diagnosis` | POST `/v1/jobs` | 202 和任务 ID，异步执行 |
| `list_jobs` | GET `/v1/jobs?limit=20` | 最近任务，网络超时后先查这里 |
| `job_status` | GET `/v1/jobs/{id}` | 队列状态和可用的分片、阶段或生成进度 |
| `diagnostic_result` | GET `/v1/jobs/{id}/result` | 有限长度的结构化摘要、局限、建议、真实可用缓存层 |
| `cancel_job` | POST `/v1/jobs/{id}/cancel` | 取消该任务，保留已写入的数据 |
| 仅 HTTP | GET `/v1/jobs/{id}/report` | 下载包含原始内容的 HTML，供人工复核 |
| 仅 HTTP | GET `/openapi.json` | 当前服务实际导出的 OpenAPI 定义 |

MCP 调用 `preflight` 和 `submit_diagnosis` 时，把下列 JSON 放入 `task` 参数。HTTP 直接 POST 下列对象。状态、结果和取消工具的参数为 `job_id`。所有任务使用 PP。普通 `prompt` 和 `messages` 二选一，支持 `chat_template_mode` 与布尔 `thinking`。当前接口只接收文本聊天。请求体最大 1 MiB，输入通过 stdin 交给诊断进程。

```json
{"mode":"l1","model":"v41-flash","messages":[{"role":"user","content":"请解释这段结果。"}],"thinking":false,"cache_top_k":5,"activation_profile":true,"activation_quant":false}
```

`activation_profile` 只观察实际激活。对照任务在 API 默认采集，CLI 保持原默认值。要验证激活伪量化，另提交 `activation_quant=true` 的受控对照并核实量化描述。`full` 执行 L0、L1 和自动选层的 L2。`cache_top_k` 控制缓存数量，full 默认诊断余弦最低的 1 层。Boundary 单独执行。

```json
{"mode":"l2","model":"v41-flash","parent_id":"替换为成功的L1任务ID","target_layers":[14]}
```

仅允许使用该父任务报告里可恢复的原始输入和实际存在的双侧缓存。检查模型配置与文件版本、输入摘要、模板模式、清单和层文件。版本检查使用路径、大小、修改时间和 inode，未逐字节散列超大权重。运行期间请保持模型目录只读。缓存层从 0 编号。

```json
{"mode":"boundary","model":"k31-pro","messages":[{"role":"user","content":"你好"}],"thinking":false,"temperature":0.9,"top_p":1.0,"top_k":20,"max_new_tokens":8,"sampling_trace_steps":8}
```

Boundary 默认只跑 Quant，`run_ref=true` 需要已注册 Ref。仅在有部署现场证据时提供 `framework_bad_reproduced`。生成参数需用 `messages` 传入。固定 `seed` 时每次单独执行。`num_runs` 最多 100，`concurrency` 最多 16，单次最多 4096 个新 token，合计最多 65536。DeepSeek-V4.1 Flash 和 Kimi K3.1 Pro 默认增量解码。`boundary.quant_first_batch` 和 `boundary.ref_first_batch` 记录首批的 `prefill_tokens`、`decode_steps`、`cached_steps` 及有解码时每步的最小、最大输入长度。服务进程设置 `ACC_BENCH_FULL_PREFIX=1` 可切回完整前缀对照，此时 `full_prefix_recompute` 为 `true`。偶现模式仅按指定位置做一次无缓存前向。

```json
{"mode":"intermittent","model":"v41-flash","capture":"case-01"}
```

`intermittent` 映射到 CLI 的 Boundary 偶现模式，仅读取注册的现场文件。使用采集的最终 ID 和位置，拒绝另传 prompt。只有 Top-K 时不估计全词表 KL 或余弦。

## 运行与数据边界

- 状态从 `queued` 进入 `running`，终态为 `succeeded`、`failed`、`cancelled` 或 `interrupted`。`succeeded` 表示产物已生成。`valid=true` 表示有可用诊断证据，`false` 表示无效，`null` 表示无法判断。即使有证据，也要核对覆盖范围。Top-1 分歧或单次高恢复率不足以认定根因。
- 同一根目录只有一个 worker，最多排队 32 个任务。服务重启保留历史状态，中断的任务不自动重跑。默认目录 `~/.accuracy_bench/jobs/<id>/` 下有 `report/`、`.job.log`、`.job.json`、`.cache/`。历史缓存由管理员按磁盘预算管理。服务与 `serve_reports.py` 隔离，任务不会覆盖仓库 `latest.html`。
- 工作目录和注册表必须放在仓库外。状态、日志和 HTML 只应供受信任的团队使用，尤其是日志和完整报告可能含有客户输入。所有持有同一令牌的调用方共享本实例的任务权限。不同客户应分开部署，勿对公网开放。
- API 摘要限制 `report_data.json` 为 32 MiB、`boundary_result.json` 为 4 MiB。超限、缺数据或错误时检查 `limitations`。完整 HTML 可通过受保护的下载接口获取。`401` 检查令牌，`409` 检查任务终态，`422` 核对参数和缓存，`503` 表示队列不可用。
