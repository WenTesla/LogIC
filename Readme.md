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

一份 `pyproject.toml` + `uv.lock` 管理两档环境，换服务器时按需要选择即可：

| 档次 | 命令 | 安装内容 | 适用机器 |
|---|---|---|---|
| 默认（`uv sync`） | `uv sync` | 仅 `numpy` / `pandas` / `tqdm` | 本机，只做分组 |
| 全量（`full` 组） | `uv sync --group full` | 上述依赖 + torch / unsloth / peft / vLLM / transformers / datasets 等 | 有 GPU 的服务器，做微调与评估 |

已配置清华 PyPI 镜像：用户级 `%APPDATA%\uv\uv.toml`，项目级 `pyproject.toml` 也固定了同一源；换服务器时只要仓库里有 `pyproject.toml` + `uv.lock`，`uv sync` 就会按同一份镜像和锁定版本安装。`full` 组按 Python 3.11/3.12 解析。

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

`requirement.txt` 是旧的完整 pip 冻结清单，仅作参考：其中存在互相矛盾的版本约束（例如 langchain-huggingface 要求 `huggingface-hub<1`，而 transformers 5.3 要求 `>=1.3`；unsloth 与 vllm 对 transformers 的要求也不一致），因此全量组只列项目实际导入的核心包，由 uv 统一解析出兼容版本并锁定在 `uv.lock`。

## 2. 配置说明

在 config.py 中至少确认以下字段：

- DATASET: 当前数据集（如 Spirit/BGL）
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

## 9. 致谢

感谢 Qwen、Unsloth、vLLM、Ollama、DeepSeek 及相关开源社区。