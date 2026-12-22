# LogIC: Accurate and Interpretable Log Anomaly Detection with Distilled LLMs

**祝贺：LogIC 论文被 WISA 2026 录用！**（Congratulations — our paper has been accepted at WISA 2026!）

![LogIC](Figures/设计.jpg)

LogIC 是一个面向日志异常检测的项目，重点解决两个问题：

- 异常检测准确性（0/1 分类）
- 检测结果可解释性（CoT/RCA）

项目当前采用 Unsloth + QLoRA 进行轻量微调，并支持使用 Ollama 或 API 生成蒸馏数据。

数据目录约定与 LogCo 保持一致：`inputs/{DATASET}/structured.csv`（解析后的原始日志）→ `core/data/preprocess.py` → `outputs/{DATASET}/grouped_logs.csv`（组级样本，训练/评估读取）。`inputs/`、`outputs/` 均为本地数据目录，已在 `.gitignore` 中忽略。普通机器无需微调，只需运行 `core/data/preprocess.py` 完成解析后的分组即可。

## 项目结构（当前版本）

所有脚本均支持以 `python -m core.<子包>.<模块>` 或 `python core/<子包>/<模块>.py` 两种方式直接运行。

- config.py: 全局配置单文件（数据集、模型路径、API 等）
- core/prompts.py: 提示词模板
- core/models/: 模型基类与 Unsloth LoRA 实现
  - base.py: `BaseQwenModel` 抽象基类与数据加载
  - train.py: Unsloth 训练脚本（AD / Distill）
  - qwen3_lora.py: 通用 LoRA 模型实现（含早停）
- core/data/: 日志分组与数据集准备
  - preprocess.py: 分组脚本（无需 GPU/微调，从 inputs 生成 outputs/grouped_logs.csv）
  - hadoop.py: Loghub Hadoop.zip 数据准备
- core/generation/: 教师模型 CoT 数据生成
  - cot_api.py: DeepSeek API
  - cot_ollama.py: Ollama
- core/evaluation/: 各后端异常检测评估
  - unsloth.py: Unsloth 基座与 LoRA 对比
  - vllm.py: vLLM 评估
  - ollama.py: Ollama 评估
  - content_ollama.py: 解释质量自动评分
  - hdfs_api.py: DeepSeek API 批量评估（HDFS）
  - hdfs_silicon.py: SiliconFlow API 批量评估（HDFS）
- utils/base.py: 分组脚本的公共配置与日志正则化工具（与 LogCo 对齐）
- paper/build-wsl.py: 通过 WSL 编译 LaTeX 论文
- pyproject.toml / uv.lock: uv 分类环境（默认仅分组；`full` 组为 LLM 微调/评估）与版本锁定

## 1. 环境配置（uv 分类环境）

一份 `pyproject.toml` + `uv.lock` 管理三档环境，换服务器时按需要选择即可：

| 档次 | 命令 | 安装内容 | 适用机器 |
|---|---|---|---|
| 默认（`uv sync`） | `uv sync` | 仅 `numpy` / `pandas` / `tqdm` | 本机，只做分组 |
| 全量（`full` 组） | `uv sync --group full` | 上述依赖 + torch / unsloth 2026.3.3 / peft / vLLM / transformers 4.57.6 / datasets 等 | 有 GPU 的服务器，微调 Qwen3 纯文本模型与评估 |
| Qwen3.5（`qwen35` 组） | `uv sync --group qwen35` | torch / unsloth 2026.3.4 / unsloth_zoo 2026.3.x / peft 0.18.1 / transformers 5.2.0 / trl 0.24.0 等，**不含 vLLM** | 有 GPU 的服务器，微调 Qwen3.5 系列 |

`full` 与 `qwen35` 对 transformers / unsloth 的要求互斥，已在 `pyproject.toml` 中声明为冲突分组，不能同时启用；切换分组时 `uv run` / `uv sync` 会自动替换 `.venv` 中的包。

已配置清华 PyPI 镜像：用户级 `%APPDATA%\uv\uv.toml`，项目级 `pyproject.toml` 也固定了同一源；换服务器时只要仓库里有 `pyproject.toml` + `uv.lock`，`uv sync` 就会按同一份镜像和锁定版本安装。两个微调组都按 Python 3.11/3.12 解析。

### 1.1 本机：仅解析后的分组（默认）

```bash
uv sync                       # 首次运行按 uv.lock 创建 .venv（不含微调依赖）
uv run python -m core.data.preprocess   # 解析后的日志分组
```

如需新增分组相关依赖，用 `uv add <包名>` 更新 `pyproject.toml` 与 `uv.lock`。

### 1.2 GPU 服务器：全量微调/评估环境

```bash
uv sync --group full                       # 按 uv.lock 安装全部依赖
uv run --group full python -m core.models.train --model_size 2B
uv run --group full python -m core.evaluation.unsloth --model_size 2B --sample_ratio 1
```

回到仅分组环境：`uv sync` 会自动移除全量组多装的包。

### 1.3 GPU 服务器：Qwen3.5 微调环境

Qwen3.5 的 `model_type=qwen3_5` 需要 transformers 5.x，而 `full` 组中的 vLLM 0.18 要求 `transformers<5`，因此单独提供 `qwen35` 组：

```bash
uv sync --group qwen35
uv run --group qwen35 python -m core.models.train --model_size 2B --sample_method template --no_4bit
```

Unsloth 官方不建议对 Qwen3.5 做 4-bit QLoRA（量化误差偏大），推荐 bf16 LoRA，因此上面加了 `--no_4bit`。RTX 3090 上 2B 的 bf16 LoRA 约需 5 GB 显存。若需 vLLM 评估，请切回 `full` 组或另装支持 Qwen3.5 的 vLLM 版本。

`requirement.txt` 是旧的完整 pip 冻结清单，仅作参考：其中存在互相矛盾的版本约束（例如 langchain-huggingface 要求 `huggingface-hub<1`，而 transformers 5.3 要求 `>=1.3`；unsloth 与 vllm 对 transformers 的要求也不一致），因此全量组只列项目实际导入的核心包，由 uv 统一解析出兼容版本并锁定在 `uv.lock`。

## 2. 配置说明

在 config.py 中至少确认以下字段：

- DATASET: 当前数据集（当前为 HDFS；可选 BGL / Spirit / Thunderbird / Hadoop）
- QWEN3_MODELS: 基座模型路径与训练超参数
- OLLAMA_MODEL_NAME: Ollama 评估/生成使用的大模型
- OLLAMA_OUTPUT_FILE: Ollama CoT 输出路径
- API_OUTPUT_FILE: API CoT 输出路径

如果你使用 API 生成 CoT，建议设置环境变量：

```bash
export DEEPSEEK_API_KEY="your_api_key"
```

## 3. 数据准备（本机只需这一步，不涉及微调）

### 3.1 结构化日志 → 分组数据

将 LogCo 解析得到的 `structured.csv` 按数据集放到：

```text
inputs/{DATASET}/structured.csv        # 如 inputs/Spirit/structured.csv
```

运行分组脚本（只依赖 pandas / numpy / tqdm，不需要 GPU）：

```bash
uv run python -m core.data.preprocess
```

默认读取 `inputs/{DATASET}/structured.csv`，输出到：

```text
outputs/{DATASET}/grouped_logs.csv
```

`{DATASET}` 默认取 `config.py` 的 `DATASET`；可用环境变量覆盖：

```bash
DATASET=BGL WINDOW_SIZE=60 STEP_SIZE=60 uv run python -m core.data.preprocess
```

- BGL / Spirit / Thunderbird：默认按固定窗口分组（组内任一异常 → 组异常，OR 标签）。
- HDFS：`structured.csv` 没有行级 `Label` 列，脚本自动按 BlockId 会话分组，并从 `anomaly_label.csv` 取标签。若找不到标签文件，用 `HDFS_LABEL_FILE=/path/to/anomaly_label.csv` 指定。
- 如需强制指定分组方式，可设置 `GROUP_TYPE=fixed|time|session`。

### 3.2 训练/评估读取的数据

`core/models/train.py`、`core/evaluation/*.py`、`core/generation/*.py` 统一读取：

```text
outputs/{DATASET}/grouped_logs.csv
```

CSV 至少包含两列：

- Templates
- Label

### 3.3 蒸馏/解释数据

默认读取：

```text
data/{DATASET}/cot_dataset.jsonl
```

常见字段：

- text
- label
- cot
- content

## 4. 训练（Unsloth + QLoRA）

### 4.1 异常检测任务训练（AD）

```bash
python -m core.models.train --model_size 2B --sample_method random
```

### 4.2 蒸馏任务训练（Distill）

```bash
python -m core.models.train --model_size 2B --use_distill_data
```

可选参数：

- --distill_data_path: 指定蒸馏数据路径
- --max_samples: 限制样本数
- --no_4bit: 关闭 4bit 量化
- --output_dir: 手动指定权重输出目录

### 4.3 权重保存路径

不指定 --output_dir 时：

- AD 任务: ./checkpoints/{DATASET}/ad/{model_name}_final
- Distill 任务: ./checkpoints/{DATASET}/distill/{model_name}_final

## 5. 评估

### 5.1 Unsloth 评估

```bash
python -m core.evaluation.unsloth --model_size 2B --sample_ratio 1 --max_test_samples 500 --output_dir results
```

可选：

- --lora_model_path: 指定 LoRA 路径
- --no_4bit: 关闭 4bit

### 5.2 vLLM 评估

仅基座：

```bash
python -m core.evaluation.vllm --model_path modelscope.cn/Qwen/Qwen3-32B-GGUF:latest --sample_ratio 1
```

基座 + LoRA：

```bash
python -m core.evaluation.vllm \
  --model_path modelscope.cn/Qwen/Qwen3-32B-GGUF:latest \
  --lora_path ./checkpoints/Spirit/distill/Qwen3.5-2B-LoRA-Unsloth_final \
  --sample_ratio 1
```

### 5.3 Ollama 评估

```bash
python -m core.evaluation.ollama --model_name modelscope.cn/Qwen/Qwen3-32B-GGUF:latest --sample_ratio 1
```

## 6. CoT 数据构建

### 6.1 使用 Ollama 构建

```bash
python -m core.generation.cot_ollama
```

输出路径默认由 config.py 中 OLLAMA_OUTPUT_FILE 控制。

### 6.2 使用 DeepSeek API 构建

```bash
python -m core.generation.cot_api
```

输出路径默认由 config.py 中 API_OUTPUT_FILE 控制。

## 7. 解释质量自动评分

```bash
python -m core.evaluation.content_ollama --model_name modelscope.cn/Qwen/Qwen3-32B-GGUF:latest --sample_ratio 0.5
```

默认读取：

```text
data/{DATASET}/cot_dataset.jsonl
```

输出到 results 目录，包含：

- avg_usefulness
- avg_readability
- avg_reasoning_ability

## 8. 常见问题

### 8.1 训练/评估时找不到数据文件

请先运行 `uv run python -m core.data.preprocess` 生成 `outputs/{DATASET}/grouped_logs.csv`，并确认数据集名与 `config.py` 的 `DATASET` 一致，且 CSV 包含 Templates/Label 列。

### 8.2 蒸馏数据 JSONL 格式异常

请确保是标准 JSONL（一行一个 JSON 对象），不要将多行纯文本直接写入文件。

### 8.3 Ollama 连接失败

先检查服务与模型：

```bash
ollama list
```

### 8.4 路径中的模型名与预期不一致

请检查 core/models/train.py 中初始化命名逻辑，确保 model_name 使用配置中的 model_name，而不是硬编码字符串。

## 9. HDFS 异常检测 SFT 实操指南（当前配置）

本节记录当前仓库已验证的 HDFS 异常检测微调流程：只做 AD 任务、不做蒸馏，统一使用 uv 环境。

### 9.1 基座模型下载

`config.py` 中 `QWEN3_MODELS[*]["base_model"]` 使用 `../models/...` 相对路径，且训练脚本以 `local_files_only=True` 加载，不会自动下载。需要先把模型放到仓库同级 `models/` 目录（本工作区已创建 `/models -> /workspace/models` 软链接）：

```bash
uvx --from modelscope modelscope download Qwen/Qwen3-0.6B --local_dir ../models/Qwen3-0.6B
uvx --from modelscope modelscope download Qwen/Qwen3.5-0.8B --local_dir ../models/Qwen3.5-0.8B
uvx --from modelscope modelscope download Qwen/Qwen3-1.7B --local_dir ../models/Qwen3-1.7B
uvx --from modelscope modelscope download Qwen/Qwen3.5-2B --local_dir ../models/Qwen3.5-2B
uvx --from modelscope modelscope download Qwen/Qwen3-4B --local_dir ../models/Qwen3-4B
uvx --from modelscope modelscope download Qwen/Qwen3-4B-Instruct-2507 --local_dir ../models/Qwen3-4B-Instruct-2507
uvx --from modelscope modelscope download Qwen/Qwen3-8B --local_dir ../models/Qwen3-8B
uvx --from modelscope modelscope download Qwen/Qwen3.5-9B --local_dir ../models/Qwen3.5-9B
uvx --from modelscope modelscope download Qwen/Qwen3-14B --local_dir ../models/Qwen3-14B
```

当前所有规格均已下载，对应关系：

| 规格 | 模型 | 体积 | 备注 |
|---|---|---|---|
| `0.6B` | Qwen3-0.6B | 1.5 GB | 纯文本 |
| `0.8B` | Qwen3.5-0.8B | 1.7 GB | 多模态 `Qwen3_5ForConditionalGeneration` |
| `1.7B` | Qwen3-1.7B | 3.8 GB | 纯文本 |
| `2B` | Qwen3.5-2B | 4.3 GB | 多模态 |
| `4B` | Qwen3-4B | 7.6 GB | 纯文本 |
| `4B Instruction` | Qwen3-4B-Instruct-2507 | 7.6 GB | 纯文本指令版 |
| `8B` | Qwen3-8B | 16 GB | 纯文本 |
| `9B` | Qwen3.5-9B | 19 GB | 多模态 |
| `14B` | Qwen3-14B | 28 GB | 纯文本 |

`models/` 已加入 `.gitignore`。Qwen3 纯文本规格（`0.6B` / `1.7B` / `4B` / `4B Instruction` / `8B` / `14B`）使用 `full` 组；Qwen3.5 规格（`0.8B` / `2B` / `9B`，多模态）必须使用 `qwen35` 组（transformers 5.2），否则会报 `model_type qwen3_5 not recognized`。RTX 3090 上 8B/9B/14B 需调小 batch size；Qwen3.5 建议加 `--no_4bit` 走 bf16 LoRA。

### 9.2 数据与划分方式

- `config.py` 当前 `DATASET = "HDFS"`，训练/评估读取 `outputs/HDFS/grouped_logs.csv`（已存在，575,061 行，其中仅 196 个唯一模板，重复率 99.97%）。
- 由于重复率极高，新增 `--sample_method template`：先按唯一模板划分（137 个训练模板 / 59 个测试模板，互不重叠），再把训练行去重，测试集保留全量原始行以便把预测映射回去。训练和评估必须都使用 `template`，否则划分不一致。
- 注意：21 个模板同时存在正常/异常标签，同一模板的预测不可能同时满足两种标签，这是数据本身的上限。

### 9.3 微调（AD，不蒸馏）

```bash
# Qwen3 纯文本模型
uv run --group full python -m core.models.train --model_size 0.6B --sample_method template

# Qwen3.5 模型（qwen35 组；官方不建议 4-bit QLoRA，推荐 --no_4bit）
uv run --group qwen35 python -m core.models.train --model_size 2B --sample_method template --no_4bit
```

首次运行前先 `uv sync --group full` 或 `uv sync --group qwen35`（两组互斥，切换时会自动替换 `.venv`）。

把 `--model_size` 换成 `0.8B` / `1.7B` / `2B` / `4B` / `"4B Instruction"` / `8B` / `9B` / `14B` 即可微调其他规格（含空格的规格名要加引号）；其中 `0.8B` / `2B` / `9B` 属于 Qwen3.5，必须用 `qwen35` 组。

不要加 `--use_distill_data` / `--distill_data_path`，否则会走蒸馏数据训练。权重输出：`./checkpoints/HDFS/ad/{model_name}_final`。

### 9.4 微调前后效果对比

```bash
uv run --group full python -m core.evaluation.unsloth \
  --model_size 0.6B --sample_method template --max_test_samples -1 --output_dir results
```

评估 Qwen3.5 模型时把 `--group full` 换成 `--group qwen35`，并加 `--no_4bit`（与训练时保持一致）。

- 评估先加载纯基座模型（zero-shot），再加载「基座 + LoRA 适配器」，同一批测试样本跑两次。
- 推理去重：401,578 条测试行只推理 59 次，再按原始下标映射回每一行计算全量指标；报告里同时给出唯一模板层面的参考指标。
- 输出：`results/Qwen3-0.6B-LoRA-Unsloth_evaluation_report.txt`，含 TP/TN/FP/FN、precision、recall、F1。
- 默认 LoRA 路径已修正为 `./checkpoints/HDFS/ad/{model_name}_final`，也可用 `--lora_model_path` 覆盖。

### 9.5 微调使用的提示词

只使用 `core/prompts.py` 的 `System_Instruction` 和 `USER_INSTRUCTION_TEMPLATE`。system 提示为：

```text
Input: a Log sequence
Task: Detect anomaly (0=normal, 1=anomalous)
Output: Must be {"status": number}

Example: {"status": 0}
```

user 模板只有 `{log_template_sequence}` 一行；assistant 目标为 `{"status": 0/1}`。训练和评估使用同一对模板。

`HDFS_System_Instruction` / `HDFS_System_Instruction_V2`、`Zero_Shot_System_Instruction` 等没有参与微调，只用于 `hdfs_api.py`、`hdfs_silicon.py`、`vllm.py` 等其他评估。若要改用 HDFS 专用提示词，必须同时修改 `core/models/train.py` 和 `core/evaluation/unsloth.py` 的 `self.SYSTEM_INSTRUCTION`，否则前后对比不成立。

### 9.6 兼容性修复

当前代码已修复以下会导致训练/评估启动失败的问题：

- `report_to=["swanlab"]` 改为 `["none"]`（swanlab 不在锁定依赖里）。
- `SFTTrainer(tokenizer=...)` 改为 `processing_class=...`（trl 0.24 已移除 `tokenizer` 参数）。
- 评估加载 LoRA 改为「基座 + `PeftModel.from_pretrained(adapter)`」，原实现把适配器目录当完整模型加载会失败。
- 训练脚本 `--sample_method` 增加 `template` 选项；评估脚本增加 `--sample_method` 并对齐默认划分。

### 9.7 超参位置

所有规格的 batch、学习率、LoRA rank 等都在 `config.py` 的 `QWEN3_MODELS` 中修改：

- 0.6B / 0.8B: batch 64, lr 2e-4, r=16, α=32, dropout 0.05
- 1.7B: batch 8, lr 1e-4, r=16, α=32
- 2B: batch 12, lr 7e-4, r=8, α=16
- 4B: batch 8, lr 5e-4, r=16, α=24
- 4B Instruction: batch 16, lr 5e-4, r=32, α=64
- 8B / 9B / 14B: batch 8, lr 5e-4, r=16, α=32

`1.7B` / `2B` / `4B` 的 batch 与 LoRA rank 已按 RTX 3090 调小。8B/9B/14B 若显存不足，继续把 `recommended_batch_size` 调到 2~4；14B 最保守。按模板划分后训练样本约 153 条（2 epochs 约 5 步），效果不明显时可调大 `epochs`。

## 10. 致谢

感谢 Qwen、Unsloth、vLLM、Ollama、DeepSeek 及相关开源社区。