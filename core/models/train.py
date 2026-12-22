# -*- coding: utf-8 -*-
# 允许直接以 `python core/.../xxx.py` 运行
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

"""
Qwen3-LoRA 通用训练脚本（Unsloth 专用版）
支持 0.6B、0.8B、1.7B、2B、4B 五种规模的模型
仅支持 Unsloth 微调流程

版本优化说明：
2. 修正推理阶段的 Prompt 模板，确保与训练阶段严格一致。
3. 增强预测结果解析的鲁棒性，采用正则表达式提取标签。
4. 优化模型状态切换机制，防止微调权重污染基座模型评估。
"""

import argparse
import os
import torch
import re
from typing import List, Tuple, Dict, Any, Optional
import warnings
from tqdm import tqdm
from datasets import Dataset
from json_repair import repair_json
import json
# Unsloth 核心导入
from unsloth import FastLanguageModel, is_bfloat16_supported
from trl import SFTTrainer, SFTConfig

from core.models.base import BaseQwenModel
from config import *
# 提示词
from core.prompts import USER_INSTRUCTION_TEMPLATE, System_Instruction,RCA_SYSTEM_INSTRUCTION


# 导入

class Qwen3_LoRAUniversal(BaseQwenModel):
    """通用 Qwen3 家族-LoRA 模型（Unsloth 专用）"""
    
    def __init__(self, model_size: str = "0.8B", load_in_4bit: bool = False):
        if model_size not in QWEN3_MODELS:
            raise ValueError(f"不支持的模型大小：{model_size}")
        
        self.model_size = model_size
        self.config = QWEN3_MODELS[model_size]
        self.model_name_hf = self.config["base_model"]
        self.model_name = self.config["model_name"]
        super().__init__(self.model_name)
        self.load_in_4bit = load_in_4bit
        
        self.tokenizer = None
        self.model = None  # Unsloth 优化后的模型
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.is_trained = False
        

        self.SYSTEM_INSTRUCTION = System_Instruction
        self.TRAINING_USER_INSTRUCTION_TEMPLATE = USER_INSTRUCTION_TEMPLATE
        # 推理时的用户指令模板（与训练保持一致）
        self.INFERENCE_USER_INSTRUCTION_TEMPLATE = self.TRAINING_USER_INSTRUCTION_TEMPLATE


    def _load_base_model(self):
        """使用 Unsloth 加载基础模型"""
        print(f"【Unsloth】加载 {self.model_size} 基础模型：{self.model_name_hf}")
        
        print(f"✓ 使用本地模型：{self.model_name_hf}")
        # Unsloth 标准加载流程，只加载本地模型  
        self.model, self.tokenizer = FastLanguageModel.from_pretrained(
            model_name=self.model_name_hf,
            max_seq_length=512,
            dtype=None,
            load_in_4bit=self.load_in_4bit,
            local_files_only=True,
        )
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
            
        print(f"✓ {self.model_name_hf} 基础模型加载成功（Unsloth 优化）")
    
    def _create_ad_instruction(self, data: List[Tuple[str, int]],out_dir = None) -> Dataset:
        """构建指令微调数据集用于提高异常检测效果"""
        instructions = []
        
        for text, label in data:
            messages = [
            {
                "role": "system",
                "content": self.SYSTEM_INSTRUCTION
            },
            {
                "role": "user",
                "content": self.INFERENCE_USER_INSTRUCTION_TEMPLATE.format(log_template_sequence=text)
            },
            {
                "role": "assistant",
                "content": f"{{\"status\": {label}}}"
            }
            ]
            full_text = self.tokenizer.apply_chat_template(
                messages, 
                tokenize=False, 
                add_generation_prompt=False
            )
            
            instructions.append({"text": full_text})
        # 如果需要，可以将构建好的指令数据保存为jsonl文件，方便后续分析和复用
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, "ad_instruction_data.jsonl")
            with open(out_path, "w", encoding="utf-8") as f:
                for item in instructions:
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
            print(f"✓ 指令数据已保存至：{out_path}")
        return Dataset.from_list(instructions)

    def _create_distill_instruction(self, distill_data_path: Optional[str], max_samples: int = 0,out_dir: Optional[str] = None) -> Dataset:
        """从 cot_dataset.jsonl 读取蒸馏SFT数据，使用RCA_SYSTEM_INSTRUCTION和USER_INSTRUCTION_TEMPLATE构建指令。"""
        default_path = os.path.join("data", DATASET, "cot_dataset.jsonl")
        file_path = distill_data_path if distill_data_path else default_path

        if not os.path.exists(file_path):
            raise FileNotFoundError(f"蒸馏数据文件不存在：{file_path}")

        instructions = []

        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                try:
                    sample = json.loads(line)
                except json.JSONDecodeError:
                    # 跳过非法JSON行，保证训练流程不中断。
                    continue

                text = str(sample.get("text", "")).strip()
                if not text:
                    continue

                label_raw = str(sample.get("label", "normal")).strip().lower()
                label_name = "Anomaly" if label_raw in {"1", "anomalous", "anomaly", "abnormal", "异常"} else "Normal"

                cot = str(sample.get("cot", "")).strip()
                content = str(sample.get("content", "")).strip()

                if cot and content:
                    assistant_response = f"<think>\n{cot}\n</think>\n\n{content}"
                elif cot:
                    assistant_response = f"<think>\n{cot}\n</think>"
                else:
                    assistant_response = content

                system_instruction = RCA_SYSTEM_INSTRUCTION.format(Label=label_name)
                user_instruction = USER_INSTRUCTION_TEMPLATE.format(log_template_sequence=text)

                messages = [
                    {
                        "role": "system",
                        "content": system_instruction
                    },
                    {
                        "role": "user",
                        "content": user_instruction
                    },
                    {
                        "role": "assistant",
                        "content": assistant_response
                    }
                ]

                full_text = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=False
                )
                instructions.append({"text": full_text})

                if max_samples > 0 and len(instructions) >= max_samples:
                    break

        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, f"distill_instruction_data.jsonl")
            with open(out_path, "w", encoding="utf-8") as f:
                for item in instructions:
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
            print(f"✓ 蒸馏指令数据已保存至：{out_path}")

        print(f"✓ 蒸馏数据加载完成：{file_path}，样本数={len(instructions)}")
        return Dataset.from_list(instructions)

    def _tokenize_function(self, examples):
        """分词函数 - 修正版"""
        # 注意：此处需要更复杂的逻辑来区分 Prompt 和 Response 以生成 labels
        # 简化方案：若使用 SFTTrainer 且数据为纯文本，建议移除手动 map 分词
        # 让 SFTTrainer 处理分词和 masking (需配合 dataset_text_field)
        # 此处仅展示当前逻辑的潜在修正方向：
        tokenized = self.tokenizer(
            text=examples["text"],  # 关键修正：使用 "text" 字段而非 "text" 列表
            truncation=True,
            padding=True,
            max_length=512, # 建议与模型 max_seq_length 一致
            return_tensors=None,
        )
        # 关键修正：复制 input_ids 作为 labels，后续需在 Collator 或此处 mask 掉 prompt 部分
        # 由于此处无法轻易区分 prompt 边界，建议改用 SFTTrainer 自动处理或自定义 Collator
        tokenized["labels"] = tokenized["input_ids"].copy() 
        return tokenized
    
    # 备用的分词
    
    def _setup_lora(self, **kwargs):
        """使用 Unsloth 配置 LoRA"""
        lora_r = kwargs.get('lora_r', self.config['lora_r'])
        lora_alpha = kwargs.get('lora_alpha', self.config['lora_alpha'])
        lora_dropout = kwargs.get('lora_dropout', self.config['lora_dropout'])
        target_modules = ["q_proj", "k_proj", "v_proj"]

        self.model = FastLanguageModel.get_peft_model(
            self.model,
            r=lora_r,
            target_modules=target_modules,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=3407,
            use_rslora=False,
            loftq_config=None,
        )
        
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        print(f"✓ Unsloth LoRA 配置完成 (r={lora_r}, α={lora_alpha}, dropout={lora_dropout})")
        print(f"  总参数：{total_params:,} | 可训练参数：{trainable_params:,}")
        print(f"  可训练比例：{trainable_params/total_params*100:.2f}%")
    
    
    def train(self, train_data: List[Tuple[str, int]], **kwargs):
        """训练模型（Unsloth 全流程）"""
        print(f"【开始训练】{self.model_name_hf}-LoRA（Unsloth 优化）")
        
        self._load_base_model()
        self._setup_lora(**kwargs)
        
        num_epochs = kwargs.get('num_epochs', self.config['epochs'])
        batch_size = kwargs.get('batch_size', self.config['recommended_batch_size'])
        learning_rate = kwargs.get('learning_rate', self.config['recommended_lr'])
        output_dir = kwargs.get('output_dir', self.config['output_dir'])

        print(f"超参数：epochs={num_epochs}, batch_size={batch_size}, lr={learning_rate}, output_dir={output_dir}")

        use_distill_data = kwargs.get("use_distill_data", False)
        distill_data_path = kwargs.get("distill_data_path", None)

        if use_distill_data:
            train_dataset = self._create_distill_instruction(
                distill_data_path=distill_data_path,
                max_samples=kwargs.get("max_samples", 0),
                out_dir=os.path.join("data", DATASET)
            )
            print(f"✓ 使用蒸馏数据进行训练，数据路径：{distill_data_path if distill_data_path else '默认路径'}")
        else:
            train_dataset = self._create_ad_instruction(train_data,out_dir=os.path.join("data", DATASET))

        tokenized_training_data = train_dataset.map(
            self._tokenize_function,
            batched=True,
            remove_columns=train_dataset.column_names
        )
        training_args_kwargs = dict(
            output_dir=output_dir,
            num_train_epochs=num_epochs,
            per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=2,
            learning_rate=learning_rate,
            lr_scheduler_type="cosine",
            warmup_steps=10,
            logging_steps=10,
            save_steps=0.1,  # 每 10% 步数保存一次
            save_total_limit=10,
            fp16=not is_bfloat16_supported(),
            bf16=is_bfloat16_supported(),
            optim="adamw_8bit",
            seed=3407,
            report_to=["none"],
            resume_from_checkpoint=output_dir,
            disable_tqdm=False,  # 显示训练进度条
        )


        training_args = SFTConfig(**training_args_kwargs)

        trainer = SFTTrainer(
            model = self.model,
            processing_class = self.tokenizer,
            args = training_args,
            train_dataset = tokenized_training_data,
            # eval_dataset = tokenized_test_data,
        )
        print("【训练启动】Unsloth 加速微调中...")
        trainer.train()
        self.is_trained = True
        print(f"✓ {self.model_name_hf}-LoRA 训练完成（Unsloth）")

    
    def save_model(self, model_path: str = None) -> None:
        """保存 Unsloth LoRA 模型"""
        if not self.is_trained:
            raise ValueError("模型尚未训练，无法保存")
        
        if model_path is None:
            # model_path = MODEL_PATHS["lora"][self.model_size]
            model_path = os.path.join("./checkpoints", DATASET, f"{self.model_name}_final")
        
        os.makedirs(model_path, exist_ok=True)
        
        self.model.save_pretrained(model_path)
        self.tokenizer.save_pretrained(model_path)
        
        # 保存为4 bit量化的版本

        print(f"✓ LoRA 模型已保存至：{model_path}")
    
    def load_model(self, model_path: str) -> None:
        """加载 Unsloth LoRA 模型"""
        print(f"【加载模型】Unsloth LoRA: {model_path}")
        
        self.model, self.tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_path,
            max_seq_length=512,
            dtype=None,
            load_in_4bit=self.load_in_4bit,
            local_files_only=True,
        )
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        FastLanguageModel.for_inference(self.model)
        self.is_trained = True
        print(f"✓ 模型加载成功：{model_path}")



def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='Qwen3 家族-LoRA 训练脚本（Unsloth 专用）')
    parser.add_argument('--model_size', type=str, choices=list(QWEN3_MODELS.keys()), help='模型规模')
    parser.add_argument('--sample_method', type=str, default='random', choices=['random', 'time', 'template'], help='数据抽样方式；template 按唯一模板划分，避免重复模板泄漏')

    parser.add_argument('--max_samples', type=int, default=0, help='最大训练样本数')
    parser.add_argument('--no_4bit', action='store_true', help='禁用 4-bit 量化')
    parser.add_argument('--use_distill_data', action='store_true', help='启用数据蒸馏训练（QLoRA + SFT）')
    parser.add_argument('--distill_data_path', type=str, default=None, help='蒸馏数据路径，默认 data/{DATASET}/cot_dataset.jsonl')
    parser.add_argument('--output_dir', type=str, default=None, help='模型输出目录，若不指定则按任务自动分流到 checkpoints/{DATASET}/{ad|distill}/')

    
    args = parser.parse_args()
    
    if not args.model_size:
        print("\n请选择模型:")
        for idx, size in enumerate(QWEN3_MODELS.keys(), 1):
            print(f"{idx}: {QWEN3_MODELS[size]['model_name']}")
        choice = input("输入数字选择模型: ")
        try:
            choice_idx = int(choice) - 1
            if 0 <= choice_idx < len(QWEN3_MODELS):
                args.model_size = list(QWEN3_MODELS.keys())[choice_idx]
            else:
                print("无效选择，默认使用 0.8B 模型")
                args.model_size = "0.8B"
        except ValueError:
            print("输入无效，默认使用 0.8B 模型")
            args.model_size = "0.8B"
    
    model = Qwen3_LoRAUniversal(
        model_size=args.model_size,
        load_in_4bit=not args.no_4bit
    )
    
    if args.output_dir:
        model_path = args.output_dir
    else:
        task_name = "distill" if args.use_distill_data else "ad"
        model_path = os.path.join("./checkpoints", DATASET, task_name, f"{model.model_name}_final")
    print(f"✓ 本次任务权重保存路径：{model_path}")

    if args.use_distill_data:
        train_data = []
        default_distill_data_path = os.path.join("data", DATASET, "cot_dataset.jsonl")
        effective_distill_data_path = args.distill_data_path if args.distill_data_path else default_distill_data_path
        print(f"✓ 启用数据蒸馏训练，数据路径：{effective_distill_data_path}")
        if args.max_samples > 0:
            print(f"✓ 蒸馏训练最大样本数限制：{args.max_samples}")
    else:
        train_data, _ = BaseQwenModel.load_data(sample_method=args.sample_method)
        if args.max_samples > 0:
            train_data = train_data[:args.max_samples]
        print(f"✓ 使用 {len(train_data)} 条样本训练")

    train_kwargs = {
                'output_dir': model_path,
                'use_distill_data': args.use_distill_data,
                'distill_data_path': args.distill_data_path,
                'max_samples': args.max_samples,
            }

    model.train(train_data, **train_kwargs)
    model.save_model(model_path)

if __name__ == "__main__":
    main()