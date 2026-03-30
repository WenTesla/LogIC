# -*- coding: utf-8 -*-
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
from typing import List, Tuple, Dict, Any
import warnings
from tqdm import tqdm
from datasets import Dataset
from json_repair import repair_json
import json
# Unsloth 核心导入
from unsloth import FastLanguageModel, is_bfloat16_supported
from trl import SFTTrainer, SFTConfig

from base_model import BaseQwenModel
from models_config import *
# 提示词
from Prompts import USER_INSTRUCTION_TEMPLATE, System_Instruction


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
        super().__init__(f"Qwen3-{model_size}-LoRA-Unsloth")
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
    
    def _create_instruction_data(self, data: List[Tuple[str, int]],out_dir = None) -> Dataset:
        """构建指令微调数据集"""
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
            out_path = os.path.join(out_dir, f"instruction_data_{self.model_size}.jsonl")
            with open(out_path, "w", encoding="utf-8") as f:
                for item in instructions:
                    f.write(f"{item['text']}\n")
            print(f"✓ 指令数据已保存至：{out_path}")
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

        train_dataset = self._create_instruction_data(train_data)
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
            # report_to=["none"],
            report_to=["swanlab"],
            resume_from_checkpoint=output_dir,
            disable_tqdm=False,  # 显示训练进度条
        )

        # if tokenized_test_data is not None:
        #     training_args_kwargs.update(
        #         fp16_full_eval=True,
        #         per_device_eval_batch_size=2,
        #         eval_accumulation_steps=4, 
        #         eval_strategy="steps", # 
        #         eval_steps=200, # 每 200 步评估一次
        #         load_best_model_at_end=True,
        #         metric_for_best_model="eval_loss",
        #         greater_is_better=False,
        #     )
        # else:
        #     training_args_kwargs.update(
        #         eval_strategy="no",
        #         load_best_model_at_end=False,
        #     )

        training_args = SFTConfig(**training_args_kwargs)

        trainer = SFTTrainer(
            model = self.model,
            tokenizer = self.tokenizer,
            args = training_args,
            train_dataset = tokenized_training_data,
            # eval_dataset = tokenized_test_data,
        )
        # if tokenized_test_data is not None:
        #     trainer.add_callback(early_stopping_callback) # 添加早停回调
        print("【训练启动】Unsloth 加速微调中...")
        trainer.train()
        self.is_trained = True
        print(f"✓ {self.model_name_hf}-LoRA 训练完成（Unsloth）")

    def _parse_prediction(self, text: str) -> int:
        text = text.strip()
        # 尝试查找独立的 0 或 1
        match = re.search(r'\b([01])\b', text)
        if match:
            return int(match.group(1))
        
        # 备用方案：查找最后一个数字
        numbers = re.findall(r'\d', text)
        if numbers:
            val = int(numbers[-1])
            return 1 if val >= 1 else 0
        # 解析JSON格式的输出
        json_result = self.parse_json_response(text)  # 尝试解析，虽然不一定成功，但可以触发修复机制
        if isinstance(json_result, dict) and "status" in json_result:
            try:
                return int(json_result["status"])
            except (TypeError, ValueError):
                pass
        print(f"⚠️ 无法解析预测结果，默认返回 0。生成文本：{text}")
        return 0  # 默认负类
    
    def parse_json_response(response: str) -> Dict[str, Any]:
        """尝试解析模型输出的JSON结果，处理可能的格式问题"""
        try:
            # 先尝试直接解析
            return json.loads(response)
        except json.JSONDecodeError:
            # 如果解析失败，尝试修复JSON格式
            repaired_json = repair_json(response)
            try:
                return json.loads(repaired_json)
            except json.JSONDecodeError:
                print("无法解析模型输出的JSON结果，返回空字典")
                return {}
            
    def predict_single(self, text: str) -> Tuple[int, float]:
        """单条文本预测"""
        if self.model is None:
            raise ValueError(f"模型 {self.model_name} 尚未初始化")
        
        # 确保处于推理模式
        FastLanguageModel.for_inference(self.model)
        
        # 提示词模板
        messages = [
            {
                "role": "system",
                "content": self.SYSTEM_INSTRUCTION
            },
            {
                "role": "user",
                "content": self.INFERENCE_USER_INSTRUCTION_TEMPLATE.format(log_template_sequence=text)
            }
        ]
        
        instruction = self.tokenizer.apply_chat_template(
            messages, 
            tokenize=False, 
            add_generation_prompt=True,  # 推理时需要生成提示
            enable_thinking=False # 不启用思考提示，直接生成结果
        )
        # 修正：tokenizer调用时加truncation和max_length，避免超长
        inputs = self.tokenizer(
            text=instruction,
            return_tensors="pt",
            truncation=True,
            max_length=512
        ).to(self.device)
        # 记录输入长度
        input_length = inputs['input_ids'].shape[1]
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=32,
                do_sample=False,
                temperature=0,
                pad_token_id=self.tokenizer.pad_token_id,
                max_length=None,  # ✅ 显式指定，避免警告
            )
        generated_ids = outputs[0][input_length:]
        generated_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        # print("【生成结果】", generated_text)
        prediction = self._parse_prediction(generated_text)
        return prediction, 0.8  # 置信度暂定为固定值

    def predict(self, texts: List[str], desc_text: str = None) -> List[int]:
        """批量预测"""
        if self.model is None:
            raise ValueError("模型未加载，请先调用 load_model() 或 train()")
        
        # 统一设置推理模式
        FastLanguageModel.for_inference(self.model)
        
        predictions = []
        tqdm_desc = desc_text if desc_text is not None else f"{self.model_name_hf} 预测中"
        
        with torch.no_grad():
            for text in tqdm(texts, desc=tqdm_desc, disable=False):
                pred, _ = self.predict_single(text)
                predictions.append(pred)
        
        # 若后续需继续训练，可恢复训练模式，但通常预测后不立即训练
        # FastLanguageModel.for_training(self.model) 
        return predictions
    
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
    parser.add_argument('--sample_method', type=str, default='random', choices=['random', 'time'], help='数据抽样方式')

    parser.add_argument('--max_samples', type=int, default=0, help='最大训练样本数')
    parser.add_argument('--no_4bit', action='store_true', help='禁用 4-bit 量化')
    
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
    
    model_path = MODEL_PATHS["lora"][args.model_size]

    train_data, _ = BaseQwenModel.load_data(sample_method=args.sample_method)
    if args.max_samples > 0:
        train_data = train_data[:args.max_samples]
    print(f"✓ 使用 {len(train_data)} 条样本训练")
    train_kwargs = {
                'output_dir': model_path
            }

    model.train(train_data, **train_kwargs)
    model.save_model(model_path)

if __name__ == "__main__":
    main()