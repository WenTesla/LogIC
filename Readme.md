

# LogIC: Accurate and Interpretable Log Anomaly Detection via LLM Distillation

## 项目简介

LogIC 面向日志异常检测任务，目标是同时提升：

- 检测效果（0/1 异常分类）
- 可解释性（生成简洁原因说明 / 推理内容）
- 部署效率（基于 QLoRA 的轻量化微调）

本仓库当前提供：

- Unsloth 训练脚本：`Train.py`
- Unsloth 评估脚本：`Eval.py`
- vLLM 评估脚本：`Eval_vllm.py`
- Ollama 评估脚本：`Eval_ollama.py`
- 解释内容评分脚本：`Eval_content_ollama.py`
- 思维链数据构建脚本：`gen.py`（Ollama）与 `generate_cot_dataset.py`（DeepSeek API）

## 1. 环境配置

推荐 Python 3.10：

```bash
conda create -n LogIC python=3.10 -y
conda activate LogIC
```

安装依赖：

```bash
pip install -r requirement.txt
```

关键依赖：

- unsloth
- ollama
- vllm（仅在使用 `Eval_vllm.py` 时需要）

## 2. 数据准备

### 2.1 分类训练/评估数据

`Train.py`、`Eval.py`、`Eval_vllm.py`、`Eval_ollama.py` 默认读取：

```text
../Logic/output/{DATASET}/grouped_logs.csv
```

CSV 需至少包含两列：

- `Templates`
- `Label`

`DATASET` 在 `models_config.py` 中配置（如 `BGL`、`Spirit`）。

### 2.2 解释质量评估数据

`Eval_content_ollama.py` 默认读取：

```text
data/{DATASET}/cot_dataset.jsonl
```

仓库中已提供示例数据目录：`data/BGL/`、`data/Spirit/`。

## 3. 模型准备

### 3.1 下载基座模型

可从以下社区下载 Qwen / Qwen3.5，并放到 `models_config.py` 对应路径：

- HF 社区
	- [Qwen3](https://huggingface.co/collections/Qwen/qwen3)
	- [Qwen3.5](https://huggingface.co/collections/Qwen/qwen35)
- 魔塔社区（推荐）
	- [Qwen3](https://www.modelscope.cn/collections/Qwen3-9743180bdc6b48)
	- [Qwen3.5](https://www.modelscope.cn/collections/Qwen/Qwen35)

### 3.2 修改配置文件

在 `models_config.py` 中至少确认：

- `DATASET`
- `QWEN3_MODELS` 中 `base_model` 路径
- `MODEL_PATHS["lora"]` 输出路径
- （如使用 Ollama）`OLLAMA_MODEL_NAME`

## 4. 模型微调（Unsloth）

最简训练命令：

```bash
python Train.py --model_size 4B --sample_method random
```

常用参数：

- `--model_size`：模型规模，候选来自 `QWEN3_MODELS`
- `--sample_method`：`random` 或 `time`
- `--max_samples`：限制训练样本数（调试时很有用）
- `--no_4bit`：关闭 4bit 量化

示例（小样本快速验证）：

```bash
python Train.py --model_size 1.7B --sample_method random --max_samples 2000
```

训练完成后，LoRA 权重默认保存到 `checkpoints/{DATASET}/...`。

## 5. 模型评估

### 5.1 Unsloth 评估（基座 vs LoRA 对比）

```bash
python Eval.py --model_size 4B --sample_ratio 1 --max_test_samples 500 --output_dir results
```

可选参数：

- `--lora_model_path`：手动指定 LoRA 路径，不指定时使用 `models_config.py` 默认值
- `--no_4bit`：关闭 4bit

### 5.2 vLLM 评估（推荐）

仅评测基座模型：

```bash
python Eval_vllm.py --model_path modelscope.cn/Qwen/Qwen3-32B-GGUF:latest --sample_ratio 1
```

评测基座 + 动态挂载 LoRA：

```bash
python Eval_vllm.py \
	--model_path modelscope.cn/Qwen/Qwen3-32B-GGUF:latest \
	--lora_path ./checkpoints/Spirit/qwen3_lora_4b_final \
	--sample_ratio 1
```

### 5.3 Ollama 评估

```bash
python Eval_ollama.py --model_name modelscope.cn/Qwen/Qwen3-32B-GGUF:latest --sample_ratio 1
```

常用参数：

- `--enthink`：启用思考模式
- `--output_dir`：报告输出目录（默认 `results`）

## 6. 思维链/解释数据生成

### 6.1 使用 Ollama 生成（`gen.py`）

```bash
python gen.py
```

默认输出：

```text
data/{DATASET}/cot_dataset.jsonl
```

### 6.2 使用 DeepSeek API 生成（`generate_cot_dataset.py`）

先设置环境变量：

```bash
export DEEPSEEK_API_KEY="your_api_key"
```

再执行：

```bash
python generate_cot_dataset.py
```

默认输出：

```text
data/{DATASET}/cot_dataset_deepseek.jsonl
```

## 7. 解释质量自动评分

对 `cot_dataset.jsonl` 的解释进行评分：

```bash
python Eval_content_ollama.py --model_name modelscope.cn/Qwen/Qwen3-32B-GGUF:latest --sample_ratio 0.5
```

评分维度包括：

- usefulness
- readability
- reasoning_ability

## 8. 输出结果

默认评估结果写入 `results/` 目录，格式为：

- `*_evaluation_report.txt`

训练权重默认在：

- `checkpoints/{DATASET}/...`

## 9. 常见问题

### 9.1 找不到数据文件

请检查 `--csv_path`（或配置中的默认路径）是否存在，且 CSV 列名为 `Templates` 与 `Label`。

### 9.2 Ollama 推理失败

先确认：

```bash
ollama list
```

并保证目标模型已拉取且服务可用。

### 9.3 vLLM 无法加载 LoRA

确认：

- `--lora_path` 指向已保存的 LoRA 目录
- LoRA rank 与脚本中的 `max_lora_rank` 设置兼容

## 10. 致谢

感谢 Qwen、Unsloth、vLLM、Ollama 及相关开源社区。



