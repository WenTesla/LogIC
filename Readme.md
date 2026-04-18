# LogIC: Accurate and Interpretable Log Anomaly Detection with Distilled LLMs


![LogIC](Figures/设计.jpg)

LogIC 是一个面向日志异常检测的项目，重点解决两个问题：

- 异常检测准确性（0/1 分类）
- 检测结果可解释性（CoT/RCA）

项目当前采用 Unsloth + QLoRA 进行轻量微调，并支持使用 Ollama 或 API 生成蒸馏数据。

## 项目结构（当前版本）

- Train.py: Unsloth 训练脚本（支持 AD 训练与 Distill 训练）
- Eval.py: Unsloth 评估脚本（基座与 LoRA 对比）
- Eval_vllm.py: vLLM 评估脚本
- Eval_ollama.py: Ollama 评估脚本
- Eval_content_ollama.py: 解释质量自动评分脚本
- Generate_CoT_Ollama.py: 使用 Ollama 构建 CoT 数据
- Generate_CoT_API.py: 使用 DeepSeek API 构建 CoT 数据
- Config.py: 全局配置（数据集、模型路径、API 等）
- Prompts.py: 提示词模板

## 1. 环境配置

推荐 Python 3.10：

```bash
conda create -n LogIC python=3.10 -y
conda activate LogIC
pip install -r requirement.txt
```

## 2. 配置说明

在 Config.py 中至少确认以下字段：

- DATASET: 当前数据集（如 Spirit/BGL）
- QWEN3_MODELS: 基座模型路径与训练超参数
- OLLAMA_MODEL_NAME: Ollama 评估/生成使用的大模型
- OLLAMA_OUTPUT_FILE: Ollama CoT 输出路径
- API_OUTPUT_FILE: API CoT 输出路径

如果你使用 API 生成 CoT，建议设置环境变量：

```bash
export DEEPSEEK_API_KEY="your_api_key"
```

## 3. 数据准备

### 3.1 异常检测训练/评估数据

默认读取：

```text
../Logic/output/{DATASET}/grouped_logs.csv
```

CSV 至少包含两列：

- Templates
- Label

### 3.2 蒸馏/解释数据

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
python Train.py --model_size 2B --sample_method random
```

### 4.2 蒸馏任务训练（Distill）

```bash
python Train.py --model_size 2B --use_distill_data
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
python Eval.py --model_size 2B --sample_ratio 1 --max_test_samples 500 --output_dir results
```

可选：

- --lora_model_path: 指定 LoRA 路径
- --no_4bit: 关闭 4bit

### 5.2 vLLM 评估

仅基座：

```bash
python Eval_vllm.py --model_path modelscope.cn/Qwen/Qwen3-32B-GGUF:latest --sample_ratio 1
```

基座 + LoRA：

```bash
python Eval_vllm.py \
  --model_path modelscope.cn/Qwen/Qwen3-32B-GGUF:latest \
  --lora_path ./checkpoints/Spirit/distill/Qwen3.5-2B-LoRA-Unsloth_final \
  --sample_ratio 1
```

### 5.3 Ollama 评估

```bash
python Eval_ollama.py --model_name modelscope.cn/Qwen/Qwen3-32B-GGUF:latest --sample_ratio 1
```

## 6. CoT 数据构建

### 6.1 使用 Ollama 构建

```bash
python Generate_CoT_Ollama.py
```

输出路径默认由 Config.py 中 OLLAMA_OUTPUT_FILE 控制。

### 6.2 使用 DeepSeek API 构建

```bash
python Generate_CoT_API.py
```

输出路径默认由 Config.py 中 API_OUTPUT_FILE 控制。

## 7. 解释质量自动评分

```bash
python Eval_content_ollama.py --model_name modelscope.cn/Qwen/Qwen3-32B-GGUF:latest --sample_ratio 0.5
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

### 8.1 训练时找不到数据文件

请检查 grouped_logs.csv 是否在默认路径，且包含 Templates/Label 列。

### 8.2 蒸馏数据 JSONL 格式异常

请确保是标准 JSONL（一行一个 JSON 对象），不要将多行纯文本直接写入文件。

### 8.3 Ollama 连接失败

先检查服务与模型：

```bash
ollama list
```

### 8.4 路径中的模型名与预期不一致

请检查 Train.py 中初始化命名逻辑，确保 model_name 使用配置中的 model_name，而不是硬编码字符串。

## 9. 致谢

感谢 Qwen、Unsloth、vLLM、Ollama、DeepSeek 及相关开源社区。