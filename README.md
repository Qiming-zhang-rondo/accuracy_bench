# acc_bench

面向 Ascend NPU 的量化精度诊断工具。用 **L1** 找到误差从哪里开始放大，用 **L2** 替换子图输出验证哪些干预有效，用 **Boundary** 将部署现场和独立 Transformers 执行结果对齐。恢复率高说明这处干预有效，还需要固定上游输入和路由检验原因。

## Agent 自动调用

通过 [MCP 和 HTTP 接入指南](docs/agent_api.md) 注册本地模型，使用 `serve_agent.py` 启动独立的鉴权服务。Agent 可查询可用模型、预检、提交、查询或取消任务、读取证据摘要。L2 用父任务 ID 绑定已有 L1 输入和真实缓存层。完整报告支持单独下载。控制服务的依赖见 [requirements-agent.txt](requirements-agent.txt)，原来的 CLI 和报告浏览器无需安装。

## 阅读交互报告

在仓库根目录运行 `python3 serve_reports.py`，打开 [参数页](http://127.0.0.1:8765/cli_params_guide.html) 或 [报告工作台](http://127.0.0.1:8765/latest.html)。更新代码后重启已有服务一次，历史页会根据本地归档重建。原先导出的独立 HTML 保持原样。部署时保留 `accuracy_checker/web/`，生成器会把页面资源内嵌到 HTML。

- **从架构图读误差**。按模型配置查看各层注意力类型、专家和已采集测点，播放逐层变化或导出 SVG。图展示逻辑结构，未采集的算子没有运行时测量值。以 Q1 为例，看到 SWA 层有误差还需对照部署侧的缓存精度、scale 算法和 V scale，浮点缓存回放无法单独验证 C8。
- **从多条输入找共性**。选择同一组模型与量化设置查看逐层热图。开启 `--activation_profile` 后，报告按输入指纹去重，在相同测点和坐标空间统计反复进入前五的离群通道。比较两个方案时要求 Ref 路径和最终 token ID 序列指纹一致。路径本身不能校验权重内容。
- **从生成过程查分歧**。Boundary 必现模式加 `--sampling_trace_steps 32`，核对 LM Head、模型返回、温度和过滤前后的分数。如果模型配置声明了 `final_logit_softcapping`，报告还会检查模型返回与预期软截断是否相符。部署框架是否也执行了同样处理，需要同位置的现场数据验证。

报告可能包含原始输入、token IDs、模型路径和生成结果。分享前检查内容，历史页还包含其他运行。仅在可信网络开放带删除功能的报告服务。

## 谁该用

- **量化算法工程师**可检查子图自身误差，安排恢复实验和回归。
- **部署工程师**可比较首次突降、最大偏差和末层残留，核对最终 token 分布。
- **框架开发者**可用现场 token IDs 重放，判断采样前是否已经出现跨框架差异。

## 新版诊断能力的覆盖范围

| 能力 | 使用条件 | 主要限制 |
|---|---|---|
| 模型结构图、跨运行对比 | 所有生成产品报告的入口按已有配置、输入指纹和归档展示 | 旧报告若缺配置，只能按已采集层展示。注意力类型色条反映配置，柱高显示实测误差 |
| 激活离群通道 | L1 / full 加 `--activation_profile`，查看实际触发的注意力输入投影、FFN / MoE 入口和 Block 输出 | 模块未执行或多次调用无法还原完整位置时标记缺测。入口激活不等同于每个专家内部激活 |
| 采样前后分数 | Boundary 必现模式加 `--sampling_trace_steps 8`，跟踪可观测的生成步骤 | 依赖生成路径能捕获 LM Head 和处理器。偶现模式和固定前向没有实际采样步骤 |
| 现场 ID 重放 | Boundary 偶现模式导入完整词表或 Top-K 采集 | Top-K 数据无法计算全词表 KL。无法仅凭重放判定 C8、通信或部署算子哪个是根因 |
| 专用模式 | 独立 DSpark 仅有 verifier 样本驱动的 L1。旧版 Kimi K3 官方 ModuleList 有 L2 限制 | 新版能力按模型和入口生效，不能据此推断已适配 TP、增量缓存或所有部署量化格式 |

### DeepSeek-V4.1 Flash 与 Kimi K3.1 Pro

在 HTML 参数页选择对应模型，或让 CLI 根据本地 `config.json` 自动识别。两个版本都使用本地文本主干和按需专家读取。初始验证建议用短文本。

```bash
python3 run_accuracy_check.py --mode l1 --model_type deepseek_v41 \
  --ref_model /models/DeepSeek-V4.1-Flash-1214 --quant_model /models/DeepSeek-V4.1-Flash-1214-quant \
  --ref_devices npu:0,1,2,3 --quant_devices npu:4,5,6,7 --compare_mode grouped_dual \
  --prefill_parallel pp --layers_per_shard 1 --cache_top_k 3 --activation_profile \
  --dtype bfloat16 --quant_method dequantize --prompt '你好'
```

- [DeepSeek-V4.1 Flash / 1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/config.json) 使用 `deepseek_v41`。文本主干按层处理 Engram、mHC、滑窗、压缩 KV、索引及候选块复用。依赖本地 tokenizer 文件。结构图只展示主干层。
- [Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/main/config.json) 使用 `kimi_k31`。按配置切换 KDA 和 Gated DSA，保留 AttnRes 和 LatentMoE。官方分词器需 `tiktoken`、`tiktoken.model`、`tokenization_kimi.py` 和结构化输入所需的 `encoding_k3.py`。官方 Python 编码器只接受已核对的文件摘要。
- 两者的 L1 / full 使用 `grouped_dual`、PP 和 `dequantize`。L2 需要新版 L1 保存的层入口状态。仅支持无 padding 的纯文本。Boundary 支持原始 ID 定点重放和生成。生成时默认缓存各层状态，每批先处理完整输入，再逐个 token 解码。V4.1 复用滑窗、压缩 KV、索引和 Engram 历史，K3.1 复用 KDA 卷积与递归状态、DSA 的索引键和 K/V。专家仍按需读取。当前未覆盖多模态、草稿模型、专用 TP 或部署缓存量化。
- 两种新模型可在 Boundary 命令前加 `ACC_BENCH_FULL_PREFIX=1` 逐步重算完整前缀，作为数值对照。查看日志 `[cache]` 或报告的“输入与复现”。例如生成 4 个 token，首个由 prefill 给出，另 3 步应看到 `decode_steps=3 cached_steps=3 max_decode_tokens=1`。只有一个输出 token 时没有 decode 步。偶现问题的定点回放仍只做一次无缓存前向。
- 已验证官方配置、权重索引、分词器、CPU 小模型和部分实际权重。整包 NPU 性能、客户转换包和部署 logits 对齐需要另行实测。

## IQuest-Q1 主模型

选择 HTML 参数页的 **IQuest-Q1**，或使用 `--model_type iquest_q1`。Ref 指向包含 `config.json` 和 tokenizer 的主模型目录，Quant 指向同一架构的量化目录。工具根据 [官方配置](https://huggingface.co/IQuestLab/IQuest-Q1/blob/main/config.json) 和 [官方推理实现](https://github.com/IQuestLab/vllm-iquest-q1) 在 PyTorch 中执行 88 个 decoder block，包含全局／滑窗 GQA、逐头 Q/K norm、partial RoPE、attention sink、稠密首层及后续 MoE。

```bash
python3 run_accuracy_check.py --mode l1 --model_type iquest_q1 \
  --ref_model /path/to/IQuest-Q1 --quant_model /path/to/IQuest-Q1-quant \
  --compare_mode grouped_dual --ref_devices npu:0,1,2,3 --quant_devices npu:4,5,6,7 \
  --layers_per_shard 1 --cache_top_k 3 --dtype bfloat16 --quant_method dequantize \
  --activation_quant --activation_quant_type AUTO --prompt '你好'
```

- **L1 / full** 使用 PP。上例按实际路由读取专家。已验证官方 `mlp.experts.fc/proj` 和 msModelSlim 融合 `routed_experts.w13_weight/w2_weight`，包括小模型的动态 INT8 和 MXFP8 权重。开启激活 QDQ 后按量化描述处理 Linear 和流式专家投影。
- **L2** 复用相同模型和输入的 L1 缓存。稠密层检查 attention、MLP，MoE 层还可检查 router 和专家聚合输出、比较路由选择。L2 的单层重放使用反量化权重；`--activation_quant` 控制 L1 的激活伪量化。
- **Boundary** 支持主模型生成及 captured token IDs / positions 的 logits 重放。生成采用浮点 KV cache。偶现模式保留完整输入前缀，只对采集位置计算词表 logits。若部署端开启 A8、C8 或 MTP，解释定界结果时需计入这些额外变量。本次范围为主模型 PP，独立 `mtp/` 草稿、C8 仿真与 IQuest 专用 TP 尚未接入。

验证覆盖 CPU 小尺寸模型的分片加载、逐层诊断、生成和重放，以及官方完整模型的索引键名核对。320B 完整权重的 A3 实机精度和耗时待验证。

## Qwen3.8-Flash-Next 文本适配

模型的真实 HF 类型为 `qwen4_exp` / `qwen4_exp_text`，不是 Qwen3.5 的别名。
需安装包含 `transformers.models.qwen4_exp` 的 Transformers（本地 CPU 对照测试使用 5.19.0）。
CLI 可使用 `--model_type qwen4_exp`（或 `qwen3_8_flash_next`），参数页面也已提供该选项。

- L1 推荐 `--compare_mode grouped_dual --prefill_parallel pp`，保留官方 GatedDeltaNet、QSA、PLE 和四路 hyper-connection 计算；最终 logits 先经过官方 `hyper_connection_mixer`。
- PLE 大词表支持整表和 `ngram_embedding.shard_N.weight` 按行分片。L1、L2、full 和 Boundary 自动识别已有检查点，无需新增参数或打开 `--activation_quant`。工具用 safetensors mmap 只读取命中行及其 scale，在 CPU 反量化后将结果传给模型。日志 `[Qwen4 PLE]` 给出格式、分组和分片数。工具不修改或导出权重。
  - ModelSlim `ple_quant_type: int8_sym` 对应 `INT8_SYM`，使用 I8 权重与同分片的 FP32 `.scale`，沿行宽分组，组长由两者形状推导。
  - ModelSlim `ple_quant_type: mxfp8` 对应 `W8A8_MXFP8`，使用 E4M3FN 权重与同分片的 U8 `.weight_scale`，每 32 个元素共享一个 E8M0 指数。
  - 也支持浮点 BF16/FP16/FP32，以及 E4M3FN 全表共用单个浮点 `ngram_embedding.weight_scale` 的 FP8 布局。缺少 scale、格式冲突、行数或组宽不匹配会报错。
- PLE 的三个哈希 buffer 必须以精确 `int64` 参与计算。若导出存成 BF16 等浮点格式，工具根据当前 Transformers/config 重建整数，只有导出值逐项等于这些整数转换到同一导出 dtype 后的值时才在内存恢复；不使用浮点 `.long()` 近似恢复、不修改 checkpoint。原始 int64 与配置冲突、缺失、NaN/Inf 或无法验证的值会报错。L1/L2 同时校验 ref/quant 的 PLE 配置语义；Boundary 单模型也使用同一加载校验。日志会打印 `[Qwen4 PLE hash] ... restored exact int64 from config`。
- L2 使用 L1 缓存中的原始 `input_ids` 和全部 hyper-connection 流，重放 PLE、注意力和 MoE。默认细粒度可分别查看 `ple.ple_embedding`（查表输出）与 `ple`（含投影、门控、卷积）的 Patch Recovery，另包含 hyper-connection 的张量投影。验证 PLE 权重量化时建议关闭激活伪量化，当前 L2 不支持 Qwen4 路由专家的激活 QDQ。不会将 QSA mask 当成 GLM indexer 的 top-k IDs 做 flip-rate 统计。
- Boundary 支持同一文本结构的生成/KV cache 与 captured-input logits replay。普通权重按 PP 分配；routed expert 沿用按需加载/反量化的小算子路径，**不是全部 BF16 expert 常驻**，不能视为部署性能基准。
- `--prefill_parallel tp` 支持 **QSA indexer Query Parallel**：L1/full 使用各自 Ref/Quant 组，Boundary 使用 `--devices`。`--qwen4_query_block 64` 控制 round-robin query 分块；`--qwen4_tp_min_tokens 1024` 控制最小启用长度，两项均可在 HTML 设置。短输入、单卡、decode 保持官方路径；无法压缩为 causal + padding 的特殊 mask 也回退官方路径。
- QSA 按可见 token 序列压缩 K（不能照搬 GLM），完整压缩块的 mean/norm/RoPE 只算一次，压缩 K 每个参与设备传输一次，Q 仅发给负责设备；原始 BF16/FP16 传输、目标卡 FP32 score。使用独立 worker/stream，不逐 query 同步；仅 gather int32 选择结果。每个 query 仍使用官方同长度 score vector 做 top-k，不改变 tie-breaking 或做近似筛选。
- **这不是整模 TP**：主 attention、GatedDeltaNet、MoE、层 placement 和 decode 不变；主 attention/dense mask 的长序列显存占用仍存在，不能据此承诺 64K prefill 已解决或 N 卡线性加速。视觉输入、MTP 比较仍未支持。日志分开记录 worker wall time（含通信/计算/等待）、indices gather 和 indexer 总时间，不将 launch time 当成设备耗时。

已用官方小尺寸模型检查按层 logits、流式 expert、PLE 分片、decode cache、L2 replay 和混合量化加载；尚未在 A3 上验证完整模型及实际量化产物，不能据此宣称整模 NPU 验收通过。

启用 indexer TP：将下面命令的 `--prefill_parallel pp` 改为 `--prefill_parallel tp`，可追加
`--qwen4_query_block 64 --qwen4_tp_min_tokens 1024`。日志出现 `[Qwen4 QSA TP]` 才表示该层实际走到并行分支。
真实双卡校验可执行 `python3 -m pytest tests/test_qwen4_tp.py::test_real_two_accelerators -q`（不足两张 NPU/CUDA 卡时跳过，不代表硬件验证通过）。

```bash
python3 run_accuracy_check.py --mode l1 \
  --ref_model /path/to/Qwen3.8-Flash-Next \
  --quant_model /path/to/quantized-checkpoint \
  --model_type qwen4_exp --compare_mode grouped_dual \
  --ref_devices npu:0,1,2,3 --quant_devices npu:4,5,6,7 \
  --prefill_parallel pp --layers_per_shard 1 --cache_top_k 1 \
  --quant_method dequantize --dtype bfloat16 \
  --prompt '你好，请简要介绍自己。'
```

### Qwen PLE 首个坏层快速诊断（不加载整模型）

如果 Layer 0 正常、Layer 1 突降，可以先运行独立脚本；默认检查零基 Layer 1
（官方配置 `ple_layer_ids=[2]`）。只读取哈希 buffer 和抽查的 ngram 行，不加载
decoder、MoE 或整张 PLE 词表，不改 L1/L2/TP 的执行逻辑。

```bash
ASCEND_RT_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 \
python3 diagnose_qwen4_ple.py \
  --ref_model /path/to/Qwen3.8-Flash-Next \
  --quant_model /path/to/quantized-checkpoint \
  --layer 1 --device npu:0 \
  --prompt 'Write a poem in the style of a limerick about a programmer debugging at 3 AM.' \
  --output reports/qwen4_ple_diagnostic.json
```

- `--device cpu` 不需要 NPU；`npu:0` 额外比较**当前安装的 Transformers** 在 CPU/NPU 上计算的行号与独立 CPU 哈希结果。仅构造 meta 上的 NGram 模块并捕获行号，不分配大词表。运行时校验失败/缺失明确记为未完成，不当作 PASS。
- 最严谨的输入是 `--l1_cache /path/to/某一层缓存.pt`（必须包含 `input_ids`），或 `--input_ids_json ids.json`（整数数组、`{"input_ids":[...]}`、`{"prompt":[...]}`）。这两种直接用记录的 IDs，不重新 tokenize。也支持与 L1 一致的 `--prompt_file` 原始文本和 `--chat_template_mode auto|always|never`；文本仅用 ref tokenizer 渲染一次，两边共用 IDs，报告记录 token hash。
- 对**完整输入**计算哈希，不截断历史。查表默认均匀抽查最多 256 个位置，另加有上限的 EOS 邻近位置；`--max_positions` 可调整。另用独立单行切片校验生产 gather，覆盖所有分片的首尾行。报告明确记录抽查范围，不表示整个词表都校验过。
- 原始 `buffer_*` 与恢复后的 `effective_buffer_*` 分开展示；跨 dtype 的原始值不会误报 PASS。`HASH_METADATA_RECOVERED` 表示经过上述严格校验后在内存重建；`HASH_METADATA_DIFFERENCE` / `HASH_ROW_DIFFERENCE` 表示有效参数/行号仍不一致，需核对配置。无法证明是配置整数的浮点导出时仍判无效，不猜测或借用另一模型的数据。
- `LOOKUP_IMPLEMENTATION_DIFFERENCE`：生产分片 gather 与独立逐行读取不同。两种读取都依赖连续行分片约定，不能靠此证明导出时的分片编号正确。
- 当 ref 为浮点表、quant 为上述两种 ModelSlim 格式时，`sampled_export_replay` 按分组规则对同一批参考行重新量化，在 FP32 比对解码值。`SAMPLED_QUANTIZATION_MATCH` 表示这些行的差异符合预计舍入，仍可从 `sampled_lookup_outputs.rel_l2` 查看实际损失。若结果不符，检查 `PLE_EXPORT_DIFFERENCE`。
- `TABLE_VALUE_DIFFERENCE`：同一行号的 ref/quant 内容不同，不等同于读取 bug，也可能来自导出或表变换。`SAMPLED_LOOKUP_ALIGNED` 仅说明本次哈希和抽查查表一致；经过整数参数恢复后所有检查通过则显示 `RECOVERED_LOOKUP_ALIGNED`，不表示原始 BF16 参数本身是精确整数。
- 本脚本**不执行 PLE 投影、门控、卷积或 activation QDQ**。若查表通过而 L1 仍异常，下一步用相同 hidden 检查 PLE 内部，尤其是开启 `--activation_quant AUTO` 时的描述文件和激活量化路径。

终端显示摘要，JSON 保存具体 buffer 值、分片映射、差异位置和下一步建议。默认输出时间戳报告，
手动指定 `--output` 会覆盖该报告文件。退出码 0 表示抽查对齐或符合预期的分组量化结果，1 表示发现待核查差异或校验未完成，
2 表示输入、元数据或运行失败；三种情况均尝试保存 JSON。

修复前的 Qwen4 L1 hidden cache 可能来自错误的 ngram 行号，新版本对 Qwen4 缓存和
latest-layer manifest 使用独立运行时版本，**不再读取旧缓存**（不删除旧文件、不影响其他模型）。
请先重跑 L1，再运行 L2；不要把旧缓存中的 hidden 手动作为新 replay 输入。

## TL;DR

> **前置**: `npu-smi info` 确认卡空闲; `OMP_NUM_THREADS=8` 防 futex livelock (streaming expert 必设)

```bash
# 一键全流程 (L1→Top-K→L2→logits→HTML, 推荐)
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=8 \
python3 run_accuracy_check.py --mode full \
  --ref_model <REF> --quant_model <QUANT> \
  --ref_devices npu:0,1,2,3 --quant_devices npu:4,5,6,7 \
  --compare_mode grouped_dual --layers_per_shard 2 --cache_top_k 1 --top_k 1 \
  --quant_method dequantize \
  --rotation_matrix <ROT>  # 仅旋转 checkpoint 需要；原生 FP8 ref 会自动解码到 --dtype

# L1 only (找坏层 + cache 供 L2 用)
python3 run_accuracy_check.py --l1 --ref_model <REF> --quant_model <QUANT> \
  --ref_devices npu:0,1,2,3 --quant_devices npu:4,5,6,7 \
  --compare_mode grouped_dual --layers_per_shard 2 --cache_top_k 1 \
  --quant_method dequantize --rotation_matrix <ROT>

# L2 only (L1 已跑过, 诊断候选层子图)
python3 run_accuracy_check.py --l2 --target_layers 11 20 33 \
  --ref_model <REF> --quant_model <QUANT> \
  --ref_devices npu:0,1,2,3 --quant_devices npu:4,5,6,7 \
  --compare_mode grouped_dual --quant_method dequantize \
  --rotation_matrix <ROT> [--mla_fine]
```

需要把 activation quant 纳入 L1 时追加：

```bash
--activation_quant --activation_quant_type AUTO
```

`AUTO` 会读取 `quant_model_description.json`，只在 quant 侧对各权重声明的 activation 格式执行 QDQ；FLOAT、回退层和 router 等未声明算子保持原精度。缺少 descriptor 时会在模型 forward 前直接报错。显式指定 `W4A4_DYNAMIC` 等类型时，只处理使用兼容激活格式的算子。

W4A4_DYNAMIC 在 NPU 上默认通过 `torch_npu.npu_dynamic_quant(..., dst_type=torch.quint4x2)` 复现部署算子的 INT4 舍入和打包，再做 QDQ 对比；`--activation_quant_backend torch` 仅用于 CPU 自检或算子差异诊断，不建议作为 NPU 精度结论。

需要验证 hidden-axis INT4 per-group 激活时，显式指定：

```bash
--activation_quant \
--activation_quant_type W4A4_INT4_PER_GROUP \
--activation_quant_group_size 128 \
--activation_quant_backend auto
```

该模式让每个 token 的每个 hidden group 独立计算对称 INT4 scale；末组不足会补零后裁剪。NPU 路径把各 feature group 重排为独立 row 后复用原生 `npu_dynamic_quant`，不会退回近似公式。注意：msModelSlim 名称里的 `PerGroup` 通常描述的是**权重**粒度，其激活仍可能是 per-token，因此 `AUTO` 不会据此猜测；只有 descriptor 明确声明 `W4A4_INT4_PER_GROUP`，或命令显式选择该类型时，才启用 per-group activation。

报告顶部会明确标记本次 L1 是“仅权重误差”还是“权重 + 激活 QDQ 联合仿真”，并记录 `quant_method`、activation type/backend。联合仿真的逐层 block output 是权重误差与 Quant 侧激活 QDQ 误差的累计结果，单次运行不能把两者的贡献拆开；若要判断激活 QDQ 的增量影响，请用同一输入分别跑一份关闭/开启 `--activation_quant` 的报告。L2 的子图反事实诊断口径独立，不重放 L1 的 activation hooks。

Chat/Instruct 模型建议使用 `--messages '[{"role":"user","content":"你好"}]'`，工具会调用 tokenizer 的 `apply_chat_template(..., add_generation_prompt=True)`；裸 `--prompt` 不会自动补 chat template。报告会记录输入方式，Prompt prefill 的最后一个 position 才是首个 Decode Token。L1 logits 对短 prompt（≤1024）默认显示全部 position；长 prompt 为避免全词表投影占满内存默认只采集最后 32 个，可用 `--logits_max_positions 0` 取消上限。

## 单独诊断 LM Head 量化

LM Head 把最后一层的隐藏状态投影成词表 logits。权重按检查点格式加载。参数页的 **LM Head 输入激活伪量化** 只控制 Quant 侧输出投影前的输入 QDQ，不改动 Ref、embedding 或 PLE 查表。CLI 和 Agent API 使用同名选项 `lm_head_activation_quant`。

| 在现有命令中追加 | L1 / full | Boundary 必现生成、偶现回放 |
| --- | --- | --- |
| `--lm_head_activation_quant auto`（默认） | 跟随 `--activation_quant` 和格式筛选 | 关闭 |
| `--lm_head_activation_quant on` | 即使 Decoder 关闭激活伪量化，也按输出头描述执行 | 只在 Quant 输出头执行 |
| `--lm_head_activation_quant off` | 保留输出头权重量化，关闭其输入伪量化 | 关闭 |

例如，先在原 L1 命令中去掉 `--activation_quant`，追加 `--lm_head_activation_quant on`，即可单独观察 LM Head 输入量化的影响。使用完整前向，去掉会提前停止的 `--l1_target_layers`。工具读取 `quant_model_description.json` 中输出头自己的格式。Qwen 缩模覆盖 `W8A8_DYNAMIC`、静态 `W8A8`（需标量 `input_scale`、`input_offset`）、`W8A8_MXFP8` 和 `W4A8_MXFP`。显式开启时，缺少描述、格式不匹配或不支持会报错。

在 **Logits → LM Head 同输入对照** 中，固定 Quant 侧经过最终归一化的输入，对照参考头、仅量化权重的头、再加输入 QDQ 的头。报告显示权重误差、激活增量、合计误差及 Top-1 翻转。恢复率为 `1 − 换回参考头后的 logits 误差 / 原始 logits 误差`，两次均与真实 Ref logits 比较。恢复率较低时，上游误差仍可能占主导。基线误差为零时不计算恢复率，启用旋转且无法确认坐标一致时跳过跨权重对照。L2 仅展示与当前层缓存属于同次 L1 的摘要。Boundary 在运行证据中记录执行状态与调用次数。

## 回放层间误差和采样过程

在 `cli_params_guide.html` 中选择对应开关，也可在原命令后追加参数。两项采集默认关闭，旧 L1 报告重新生成后可回放已有的逐层指标，未采集的激活与采样分数需要重新运行。

| 问题 | 模式与参数 | 报告位置 |
| --- | --- | --- |
| 从哪一层开始偏离，尖峰集中在哪些通道 | L1 / full 加 `--activation_profile` | 层间误差回放，可播放、点选层、按命中率跳转、切换热图色标 |
| LM Head 到温度缩放前的分数有没有变化 | Boundary 必现加 `--sampling_trace_steps 32` | 采样链路回放，选择 Ref / Quant、运行编号和实际生成 token |

**激活诊断**在同一次前向中记录 Block 输出、可观测的注意力查询或融合投影输入、FFN / MoE 模块入口。投影输入在激活伪量化 hook 之前采集。`--activation_quant` 仍独立控制是否做激活伪量化。统计按 token 分块，报告只保存摘要和最多 16 × 48 格的最大绝对值热图。Ref 与 Quant 分别使用各自原生坐标，旋转后不能直接对比同一通道号。

筛查条件为 `|x| > 6 × RMS(当前 token)`。同一通道命中至少 2 次且占比达到 20% 时提示高频。峰值比则以整个测点的 RMS 为分母。两个指标用于选择验证实验，均不能直接判定根因。

- 固定投影输入通道在多条样本中反复出现尖峰时，可在该分支试 SmoothQuant，保留原有残差输入。
- 多层残差尖峰在归一化后仍影响量化时，可在支持等价旋转的模型上验证 QuaRot，对照反旋后的误差和最终 logits。
- 评估 AWQ / SSZ 前先固定输入和 MoE 路由，关闭激活伪量化，确认权重误差仍显著，并检查权重量化器与目标格式是否兼容。

**采样追踪**仅用于 Transformers 必现生成。每次跟踪前 1–256 步，0 关闭，不改变生成长度或重新抽样。按全词表 FP32 快照比较 LM Head、模型返回和温度缩放前的分数，记录变化项数、最大差值、变化示例、温度缩放后与处理链末端的 Top-5，以及实际选中 token 的分数和概率。各阶段概率由 CPU softmax 计算，贪心生成仍按最大分数选词。没有温度算子时对比首个采样过滤器前的分数，连过滤器也没有时取处理链末端。未观测到的阶段会标明。L1 的 prefill 和偶现模式的固定 token 回放都不执行采样。

追踪会增加设备到 CPU 的同步和统计开销，建议先看 1–32 步。`boundary_runs.jsonl` 按运行归档全部采集摘要，HTML 和 `report_data.json` 每侧最多内嵌 8 次、合计不超过 256 步，优先保留检测命中的整次运行。

## 定界使用实例

定界回答的是“坏输出来自量化权重，还是来自部署框架”。`--quant_model` 运行 Transformers 反量化基线；提供 `--ref_model` 后还会增加参考基线。参考 checkpoint 可以是 BF16/FP16，也可以是配置声明的原生 FP8：工具会先按 E4M3 + block scale 解码到 `--dtype`（A3 默认 BF16），不会要求 NPU 直接执行 native FP8。

```bash
# 1. 本地复现：ref + 量化模型 + Transformers generate
ASCEND_RT_VISIBLE_DEVICES=0,1 \
python3 run_accuracy_check.py --mode boundary \
  --ref_model <BF16_REF> --quant_model <QUANT_MODEL> \
  --devices npu:0,1 --dtype bfloat16 \
  --prompt "请计算 17 * 23，并只输出结果" --max_new_tokens 64

# 2. 加入部署框架坏输出：判断 vLLM/MindIE 与 Transformers 是否同样复现
python3 run_accuracy_check.py --mode boundary \
  --ref_model <BF16_REF> --quant_model <QUANT_MODEL> \
  --devices npu:0,1 --framework_name vllm-ascend \
  --framework_bad_output "<从部署服务复制的完整坏输出>" \
  --prompt "<触发该坏输出的原始 prompt>" --max_new_tokens 128

# 3. Chat 模型：messages 必须是合法 JSON，工具会调用 apply_chat_template
python3 run_accuracy_check.py --mode boundary \
  --ref_model <BF16_REF> --quant_model <QUANT_MODEL> --devices npu:0,1 \
  --messages '[{"role":"user","content":"比较 0.1 和 0.01"}]' \
  --thinking none --max_new_tokens 128

# 4. 大模型独占 16 卡：Quant-only，多批并发复现偶现问题
# request.json 可直接使用 {"model":..., "max_tokens":..., "messages":[...]} 格式
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 OMP_NUM_THREADS=8 \
python3 run_accuracy_check.py --mode boundary \
  --quant_model <GLM52_QUANT_MODEL> \
  --devices npu:0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
  --prompt_file request.json --no_ref \
  --framework_name vllm-ascend --framework_bad_reproduced true \
  --num_runs 100 --concurrency 10 --expert_chunk_size 8 --output_dir reports
```

`--num_runs` 是总结果数，`--concurrency` 是每个纯 Transformers generate batch 的样本数；上例会生成 100 条结果（约 10 批），不是 1000 条。完整逐次输出写入 `boundary_runs.jsonl`，汇总写入 `boundary_result.json`。`--stop_on_first_badcase` 可在首批命中后停止后续批次。请求 JSON 的 `max_tokens` 会在未显式指定 `--max_new_tokens` 时自动采用；`model` 只记录为证据，实际 checkpoint 始终由 `--quant_model` 指定。

GLM-5.x 量化 MoE 的 boundary 路径会把 routed expert 以 W4/W8 压缩形态按 layer 常驻所属 NPU，并把同一 chunk 命中的 experts 合并反量化，不再逐 token 从 CPU 搬运 BF16 expert。decode 默认还为每层保留 16 个 BF16 热 expert，prefill 不写入该缓存。`--expert_chunk_size` 控制临时 BF16 峰值，默认 8；显存紧张可降到 4，显存充足可尝试 16。`ACC_BOUNDARY_EXPERT_CACHE_PER_LAYER=0/8/16/...` 可调整热缓存；设置 `ACC_BOUNDARY_RESIDENT_EXPERTS=0` 可回退到 CPU compact streaming 以排查运行时兼容问题。

GLM 的超长 prefill 默认使用 PP（按层分片）并对 DSA indexer 做内存有界的 query/key 分块。若显存允许、希望把昂贵的 indexer `QK^T` 计算分摊到同一侧的多张卡，可加 `--prefill_parallel tp`。TP 默认使用 Query Parallel：helper 按 query block round-robin 分配任务，每个实际计算的 score tensor 的 query 维不超过 `query_block`；完整 K 在一次 forward 内复制一次，本地 running top-k 即为 exact 全局结果，最后只回传 indices。模型层和 KV cache 仍按 PP 放置。Ref/Quant 两侧分别复用各自的 `--ref_devices` / `--quant_devices` 设备组，单卡组会自动回退 PP 路径。设置 `ACC_GLM_DSA_TP_STRATEGY=key` 可保留旧 K-axis TP 作为性能基线，默认值为 `query`。

Transformers 的 eager/SDPA 在 indexer 之后还会生成一次完整 attention `Q×K`。长 prefill 会自动改为仅对 DSA 选中的 top-k 做 query/selected-key 分块和 exact online softmax，不创建 dense sparse mask。`--prefill_parallel tp` 时 attention query blocks 也会 round-robin 到同一侧的全部 TP devices，完整 K/V 每 helper 每层只复制一次，最后只 gather attention output；`pp` 时保留 owner 单卡 blockwise 路径。默认 attention 分块为 query 64、selected key 512；显存更紧时可分别调小 `ACC_GLM_DSA_ATTN_QUERY_BLOCK` 和 `ACC_GLM_DSA_ATTN_SELECTED_BLOCK`，显存充足时调大可减少 launch 次数。该优化只作用于超过 `ACC_GLM_DSA_BLOCKWISE_THRESHOLD` 的 eager/SDPA prefill；短序列、训练、Flash-MLA、decode 和 KV cache 接口保持原路径。

不想创建请求文件时，可把同一个对象直接传给 `--request_json`（参数指南页面也提供直接粘贴文本框）。如果 prompt 很长，不能把完整 JSON 放进 argv；使用 stdin 方式：

```bash
python3 run_accuracy_check.py --mode boundary --quant_model <QUANT> \
  --devices npu:0,1 --no_ref --num_runs 10 --concurrency 2 \
  --request_json '{"model":"glm-52","max_tokens":4096,"messages":[{"role":"user","content":"完整问题"}]}'
```

```bash
cat <<'REQUEST_JSON' | python3 run_accuracy_check.py --mode boundary \\
  --quant_model /path/to/quant --devices npu:0,1 --request_json_stdin
{"model":"glm-52","max_tokens":4096,"messages":[{"role":"user","content":"超长完整问题"}]}
REQUEST_JSON
```

Boundary 也可以直接在参数页的 Prompt 文本框粘贴已渲染的超长 Jinja/ChatML 文本；页面会生成 `--prompt_stdin` heredoc，避免把全文放进命令行参数。

如果对方给的是已经包含 `[gMASK]`、`<|sop>`、`<|assistant|><think>` 等标记的完整 Jinja/ChatML 字符串，建议原样保存为 `prompt.txt`，然后使用：

```bash
python3 run_accuracy_check.py --mode boundary \\
  --quant_model /path/to/quant --devices npu:0,1,2,3 \\
  --prompt_file /path/to/prompt.txt --max_new_tokens 4096 --no_ref
```

`.txt`/`.prompt` 会作为已渲染 prompt 直接送 tokenizer，不会再次套模型 chat template；JSON 文件仍按原有 messages 格式处理。

结果含义：`WEIGHT_OR_QUANTIZATION` = Transformers 量化基线也复现、ref 正常或未运行；`INFERENCE_FRAMEWORK` = Transformers 正常、部署框架复现；`BOTH` = ref/量化/框架均复现；`INCONCLUSIVE` = 输出过短或证据不足；`INVALID_RUN` = 某次模型运行未完成。没有部署框架坏输出时，也可用 `--framework_bad_reproduced true` 记录外部已确认的复现事实；两者都没有时不能单独证明框架有问题。

## 能力

| 能力 | 干什么 | 状态 |
|------|--------|------|
| **L1** | 逐 decoder block 比 hidden_states, 找 cos_sim 最低层 | ✅ |
| **定界** | 反量化 (BF16 round-trip, 非无损) → generate, 区分"量化坏" vs "推理框架坏" | ✅ |
| **L2** | 子图反事实替换, 测 Recovery Ratio, 输出 RootSuspect (假设: 候选子图为误差**充足原因**, 不作必要性主张) | ✅ |
| **HTML 报告** | 比较口径 + L1/L2/Logits + 历史侧边栏，自包含 | ✅ |
| **A4 激活量化** | MXFP4 (E2M1) + INT4 per-token / hidden-axis per-group, W4A4 全链路 | ✅ |
| **Bad Case 工作流** | manifest + 单点 clip + GT 对比 | ✅ |

## 报告历史与本地删除

每次 L1/L2/full/boundary 报告默认归档在：

```text
reports/<模型名>_<模式>_<时间戳>/
```

仓库根目录的 `latest.html` 指向 `reports/index.html`。查看报告请统一启动专用报告服务；它会在启动时用当前代码重建 `latest.html`/历史索引，并提供历史删除和长序列 logits position 的按需 Top-K 明细加载。直接用 `file://` 或 `python3 -m http.server` 只能读取静态文件，不能使用这些动态功能（删除请求会返回 HTTP 501，未预加载 position 也无法加载概率图）：

```bash
python3 serve_reports.py --host 0.0.0.0 --port 8765
```

然后打开 `http://127.0.0.1:8765/latest.html`，在左侧历史记录上点击右键，选择“删除并释放本地文件”。远程机器可把端口改为实际开放端口，例如 `--port 8766`，并使用 `http://<server_ip>:8766/latest.html`。服务只允许删除 `reports/` 内含 `report_data.json` 的独立运行目录，删除后会自动重建历史索引。

## 对比

| 工具 | L1 找坏层 | 定界 (框架 vs 权重) | L2 反事实根因 | 端到端评测 |
|------|----------|---------------------|---------------|-----------|
| **acc_bench** | ✅ | ✅ | ✅ | — |
| vllm-ascend 自带 | basic | ✗ | ✗ | — |
| msmodelslim | ✗ | ✗ | ✗ | — |
| ais_bench | ✗ | ✗ | ✗ | ✅ |

> acc_bench 差异化: L2 反事实子图诊断（Recovery Ratio + RootSuspect）是其它工具没有的。

## 支持范围

- **模型**: GLM-5.1/5.2 / **DeepSeek-V4 / V4.1 Flash** / IQuest-Q1 / Qwen3.8 Flash Next / Qwen3 / Qwen3MoE / Qwen3VL / Qwen3.5 MoE / **Qwen3.6** / **Kimi K3 / K3.1 Pro** / **DeepSpec、Speculators DSpark standalone draft（专用 L1）**
  > DeepSeek-V4 使用 Transformers 官方实现（建议 `transformers>=5.12.0`）。L1 支持 4 路 mHC、HCA/CSA、hash/top-k MoE、packed experts 与最终 `hc_head`；L2 cache 会保存 hash routing 所需的 input ids；boundary 对 W4/W8 packed experts 使用紧凑权重常驻/流式反量化。超过 8192 token 时默认启用 memory-bounded indexer/attention，避免构造完整 query×compressed-KV 矩阵。可用 `ACC_DEEPSEEK_V4_BLOCKWISE_THRESHOLD`、`ACC_DEEPSEEK_V4_QUERY_BLOCK`、`ACC_DEEPSEEK_V4_KEY_BLOCK` 调整。
  > Kimi K3 已支持 text backbone 的 KDA/MLA、Stable LatentMoE、AttnRes、SiTU 和嵌套 MXFP4 配置。`--kimi_kda_backend auto` 在 Ascend 上会在加载 remote code 前安装纯 PyTorch import shim，并使用原生 PyTorch/NPU 短卷积、gated RMSNorm 和 KDA recurrence；该路径不要求安装 `fla-core`，也不会进入 CANN 8.5.1 无法编译的 FLA Triton 路径。确认环境内核兼容后可显式选 `chunk` 或 `fused_recurrent`。
  > Kimi K3 官方 896-expert `ModuleList` 必须用 `--compare_mode grouped_dual` 跑 L1。该模式在骨架构造阶段每层只保留一个无权重 expert 占位，仅流式读取 router 实际命中的专家；量化权重默认以压缩形态传到目标设备后再反量化。非当前 shard 的 attention/router/shared expert 保持 meta，不会先全量加载到 CPU/NPU 再卸载。若目标运行时缺少反量化所需算子，可临时设置 `ACC_STREAM_DEQUANT_DEVICE=cpu` 回退到 CPU 反量化；对于不支持 native FP8 的 NPU，MXFP8 routed expert 会先在 CPU 将 FP8 payload 无拷贝重解释为 uint8，再把原始字节传到 NPU 查表解码并执行矩阵计算；若该 raw-byte 路径也不受运行时支持，才自动退回 CPU 解码后传回 BF16。MoE 层 L2 暂不物化全部专家，会明确拒绝并提示使用流式 replay/内部 packed 模型。
  > Streaming expert 默认复用 NPU allocator 缓存，避免每个 expert chunk 强制 `empty_cache`；若特定 torch_npu/CANN 组合出现持续显存增长，可临时设置 `ACC_STREAM_EMPTY_CACHE=1` 恢复保守回收。运行日志会按 shard 输出 load / forward / cleanup 耗时，便于区分读盘、计算和回收瓶颈。
  > `grouped_dual` 会按轮次向同侧各张 NPU 交错下发 expert，再统一同步；多卡不再逐卡串行等待。当 ref/quant 设备组互不重叠时，两侧 forward 也会自动并发；设备重叠、DEBUG 模式或设置 `ACC_DUAL_FORWARD_SERIAL=1` 时自动使用串行路径。
  > GLM-5.2 (head_dim=192, indexer_types) 需按 `reference_glm_version_identification` 自行校验结构和子图兼容性
- **量化格式**: W8A8 / W4A8 / W4A4 / MXFP8 / MXFP4 / compressed-tensors (自动识别)
- **覆盖**: 多模型族 × 6 量化格式 × 多个已验证 bad case (GLM-5.1 W4A8 GT HIT layer 77 o_proj；Kimi K3/Qwen3.6 待内网 NPU 回归)

### DSpark：参数对齐与使用边界

DSpark 是 speculative decoding 的 draft/speculator，不是可独立 `generate` 的目标模型。acc_bench 会在加载权重前强校验 ref/quant 的 `block_size`、`num_anchors`（若配置固定）、draft 层数、目标 hidden 层 ID/顺序、hidden/vocab size、attention heads/head_dim、FFN、RMSNorm、RoPE、mask token、verifier 模型、Markov head、confidence head 和 `sample_from_anchor`；任何一项不一致都会终止，避免比较两套不同 draft 契约。

支持两种 standalone checkpoint 格式：

- DeepSpec 官方格式：`Qwen3DSparkModel` / `Gemma4DSparkModel`。官方仓库当前不是 pip package：clone `deepseek-ai/DeepSpec`、安装其 `requirements.txt`，并把仓库根目录加入 `PYTHONPATH`
- Speculators 标准格式：`DSparkDraftModel` / `speculators_model_type=dspark`，安装 `pip install speculators`。其 `config.json` 中 `speculators_config.verifier.name_or_path` 必须在内网可解析；draft checkpoint 通常不重复保存 embedding/LM head，工具会按官方加载路径从 verifier 补齐

`K3DSparkModel`（例如 Inferact/Kimi-K3-DSpark）、带 `_torchspec_version` 的 TorchSpec checkpoint，以及仅靠 `auto_map` 加载的 SpecForge checkpoint 会被识别，但不会被误当成上述两种格式运行。它们的 forward/runtime 契约不同：Kimi K3 原生格式依赖 vLLM MLA DSpark runtime，且 `block_size` 不在 checkpoint 中，而由部署参数 `speculative_config.num_speculative_tokens` 提供。acc_bench 当前会明确拒绝这类 standalone L1；部署定界请传 verifier/目标模型并提供 `--framework_bad_output`。截至本版本，vLLM Ascend 的 DSpark 仍处于 RFC/开发状态，不能把 CUDA/AMD 上可运行直接等同于 NPU 已可运行。

先用对应 verifier/目标模型导出一条 `.pt` 样本。这个文件不是 DSpark checkpoint 的标准附件，也不会由 acc_bench 从 prompt 猜测生成；它记录 verifier 对一条真实输入执行 forward 时的中间激活。必需字段为 `input_ids`、`hidden_states`（别名 `target_hidden_states`）和 `loss_mask`；Speculators 格式还必须包含 `verifier_last_hidden_states`。`hidden_states` 可为 `[B,S,N,H]` 或 `[B,S,N*H]`，其中 `N` 必须等于配置中的目标层数量。

```python
torch.save({
    "input_ids": input_ids,                       # [B, S]
    "hidden_states": auxiliary_hidden_states,    # [B, S, N, H] 或 [B, S, N*H]
    "loss_mask": loss_mask,                      # [B, S]
    "verifier_last_hidden_states": last_hidden,  # [B, S, H], Speculators 必需
    "document_ids": document_ids,                # 可选；缺省按单文档处理
}, "dspark_sample.pt")
```

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1 \
python3 run_accuracy_check.py --mode l1 --model_type dspark \
  --ref_model <BF16_DSPARK_DRAFT> --quant_model <QUANT_DSPARK_DRAFT> \
  --dspark_sample /path/to/dspark_sample.pt --dspark_seed 0 --dspark_max_anchors 8 \
  --ref_device npu:0 --quant_device npu:1 \
  --compare_mode dual --quant_method dequantize --dtype bfloat16
```

`--dspark_max_anchors` 控制单次诊断的显存峰值，工具还会按样本有效 anchor 数和 checkpoint 上限自动下调。当前边界：standalone DSpark 支持 draft backbone、Markov head、confidence head 和 draft logits 的 L1 对齐；不支持普通 CausalLM L2、prompt-only、`full`/`boundary` 或 `fake_quant`。对“部署 DSpark 后是否仍有坏输出”做定界时，`--quant_model` 应传 verifier/目标模型（或可独立生成的融合 checkpoint），并把 DSpark 部署输出作为 `--framework_bad_output`；不要把 standalone draft 当成生成模型。

## 使用约束

1. **必须提供参考 ref 模型**（BF16/FP16 或配置声明的原生 FP8；A3 上原生 FP8 会自动解码到 `--dtype`，不支持无 ref 比对）
2. **L2 前必须先跑 L1** (`--l1 --cache_top_k N` 或 `--l1 --l1_target_layers ...`)
3. **`--rotation_matrix`**: 只在 checkpoint 确实使用 QuaRot 等旋转且 R 未融合进权重时传；普通非旋转 W8A8 不传。不能仅凭“BF16 ref vs W8A8 quant”判断存在旋转
   > 前提: R 独立可逆且 ref/quant 使用同一旋转契约；不确定时先检查量化配置与权重生成参数
4. **MoE 强烈推荐 `grouped_dual`**: 8 卡并行 expert chunk, L1 从 70min → 7min (10x)；Kimi K3 为必选
5. **`dtype`** 仅 `bfloat16`/`float16`; NPU 推荐 `bfloat16` (Cube 原生), `float16` 注意激活溢出; ref 与 quant 必须一致; 模型自动 `eval()`
6. **L1 对 MoE router/DSA 层有已知 false-positive** (router softmax 附近 cos_sim 常偏低, 不一定是量化真正出错), 建议配 `v2_metrics` 的 `router_flip_risk` 信号交叉筛
7. **DSpark 必须提供 verifier hidden-state 样本**: 不接受随机 hidden 或仅 prompt；`grouped_dual` 对 dense draft 无意义，使用专用 dual-device 路径

> Cache 机制: 默认 `./.acc_cache/`, 可 `--cache_dir` 或 `ACC_CACHE_DIR` 环境变量覆盖。L1/L2 使用规范化后的输入样本标识（区分 raw prompt 与 chat messages）；同一模型存在多个 prompt 缓存时，L2 不会再回退并任取一个不匹配的缓存。
> 
> HTML 报告: `l1` / `l2` / `full` 成功后都会生成 `report_data.json` 与 `product_report.html`，并按运行独立归档；未指定 `--output_dir` 时写入带时间戳的 `reports/<model>_<mode>_<time>/`。即使重复指定同一非空目录，也会自动使用带时间戳的同级目录，避免覆盖历史
> 
> 当前与历史报告统一入口: 在项目根目录运行 `python3 serve_reports.py --host 0.0.0.0 --port 8765`，桌面浏览器固定打开 `http://[your_ip]:8765/latest.html`；页面默认显示最新结果，左侧边栏可切换全部历史记录，并可右键删除本地归档。`python3 -m http.server` 只能提供静态文件，删除请求会返回 HTTP 501。
> 
> 同一个 `serve_reports.py` 服务也会提供交互式命令生成器与完整参数表：打开 `http://[your_ip]:8765/cli_params_guide.html`；也可运行 `python3 run_accuracy_check.py --help`
> 
> 默认不打印 hidden norm / MoE L3 expert 等开发上下文；需要这些诊断时追加 `--debug`

## 架构

```
run_accuracy_check.py (7 modes: screening/boundary/l1/l2/full/report/inference)
├── L1: ShardedBlockComparator (layer1_block_compare.py)
│   ├── model_loader.py — 分片加载 / 3D expert / 反量化
│   ├── dspark.py — draft 参数契约 / verifier cache / 专用 L1
│   ├── *_fake_quant.py — MXFP8/MXFP4/INT4 激活伪量化
│   └── model_structure.py — 统一结构/能力探测（含多模态 wrapper、Kimi K3）
├── 定界: inference_check.py — NPU 加速反量化 → generate → 重复检测
├── L2: subgraph_locate.py — 反事实子图诊断
│   ├── operator_patcher.py / weight_patcher.py — output/weight patch
│   ├── replay_provider.py — DSA topk_indices 传递
│   └── v2_metrics.py — 6+3 筛选指标
└── html_report.py / inference_html.py — 报告生成
```

> 详见 `docs/architecture.md`

## 不足 / 路标

- **L0 完整性校验**: 未合入 (路标)
- **DeepSeek V3.2 专用 remote-code 路径**: 未合入；DeepSeek-V4 官方 Transformers 路径已支持
- **多轮 generate N tokens 对齐**: 未支持 (路标)

> 详见 `docs/roadmap.md` 和 `docs/capability_gap.md`

## Contributing

- 新模型接入: 优先扩展 `model_structure.py` 的稳定结构能力和 `subgraph_locate.py` 的子图能力；不要按模型名复制一套 Adapter
- 坏算子经验库共建: 欢迎提 issue 沉淀 "坏层 → 坏算子 → 修复建议" 案例

## 更新日志

见 `CHANGELOG.md`
