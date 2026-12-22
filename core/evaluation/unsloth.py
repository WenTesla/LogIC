# -*- coding: utf-8 -*-
# 允许直接以 `python core/.../xxx.py` 运行
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

"""
Qwen3-LoRA 评估脚本（Unsloth 专用版）
支持 0.6B、0.8B、1.7B、2B、4B 五种规模的模型
仅保留评估流程（基础模型 vs LoRA 模型）

版本优化说明：
1. 移除训练、LoRA 配置、保存等无关功能，聚焦评估。
2. 保持推理 Prompt 与既有模板一致。
3. 增强预测结果解析的鲁棒性。
"""

import argparse
import os
import torch
import re
from typing import List, Tuple, Dict, Any
from tqdm import tqdm
from json_repair import repair_json
import json
from unsloth import FastLanguageModel
from peft import PeftModel

from core.models.base import BaseQwenModel
from config import *
# 提示词
from core.prompts import USER_INSTRUCTION_TEMPLATE, System_Instruction


# 导入

class Qwen3_LoRAUniversal(BaseQwenModel):
    """通用 Qwen3 家族评估模型（Unsloth 专用）"""
    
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
        self.max_seq_length = 2048
        self.max_new_tokens = 32
        self.max_input_tokens = self.max_seq_length - self.max_new_tokens
        
        # 系统的指令
        # self.SYSTEM_INSTRUCTION = SYSTEM_INSTRUCTION_V1
        # self.SYSTEM_INSTRUCTION = SYSTEM_INSTRUCTION_V2
        self.SYSTEM_INSTRUCTION = System_Instruction
        self.INFERENCE_USER_INSTRUCTION_TEMPLATE = USER_INSTRUCTION_TEMPLATE


    def _load_base_model(self):
        """使用 Unsloth 加载基础模型"""
        print(f"【Unsloth】加载 {self.model_size} 基础模型：{self.model_name_hf}")
        
        print(f"✓ 使用本地模型：{self.model_name_hf}")
        # Unsloth 标准加载流程，只加载本地模型  
        self.model, self.tokenizer = FastLanguageModel.from_pretrained(
            model_name=self.model_name_hf,
            max_seq_length=self.max_seq_length,
            dtype=None,
            load_in_4bit=self.load_in_4bit,
            local_files_only=True,
        )
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
            
        print(f"✓ {self.model_name_hf} 基础模型加载成功（Unsloth 优化）")
    
    def train(self, train_data: List[Tuple[str, int]], **kwargs):
        raise NotImplementedError("Eval.py 仅保留评估功能，不支持训练。")

    def _parse_prediction(self, text: str) -> int:
        json_result = self.parse_json_response(text)  # 尝试解析，虽然不一定成功，但可以触发修复机制
        if isinstance(json_result, dict) and "status" in json_result:
            try:
                return int(json_result["status"])
            except (TypeError, ValueError):
                pass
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

        print(f"⚠️ 无法解析预测结果，默认返回 0。生成文本：{text}")
        return 0  # 默认负类
    
    @staticmethod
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
            max_length=self.max_input_tokens
        ).to(self.device)
        # 记录输入长度
        input_length = inputs['input_ids'].shape[1]
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                temperature=0,
                pad_token_id=self.tokenizer.pad_token_id,
                use_cache=False,  # ✅ 禁用 KV Cache，避免状态污染
                max_length=None,  
            )
        generated_ids = outputs[0][input_length:]
        generated_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        # print("【生成结果】", generated_text)
        prediction = self._parse_prediction(generated_text)
        return prediction, 0.8  # 置信度暂定为固定值

    def predict(self, texts: List[str], desc_text: str = None) -> List[int]:
        """批量预测：先对重复模板去重推理，再按原顺序映射回每条样本。"""
        if self.model is None:
            raise ValueError("模型未加载，请先调用 load_model() 或 train()")

        # 统一设置推理模式
        FastLanguageModel.for_inference(self.model)

        # 去重：相同模板只推理一次，随后映射回全部原始行
        unique_texts = list(dict.fromkeys(texts))
        text_to_idx = {text: idx for idx, text in enumerate(unique_texts)}
        print(f"去重推理：{len(texts)} 条样本 -> {len(unique_texts)} 条唯一模板")
        if len(unique_texts) < len(texts):
            print(f"跳过重复推理 {len(texts) - len(unique_texts)} 条，预测结果将按下标映射回原始样本")

        unique_predictions = []
        tqdm_desc = desc_text if desc_text is not None else f"{self.model_name_hf} 预测中"

        with torch.no_grad():
            for text in tqdm(unique_texts, desc=tqdm_desc, disable=False):
                pred, _ = self.predict_single(text)
                unique_predictions.append(pred)

        return [unique_predictions[text_to_idx[text]] for text in texts]
    
    def save_model(self, model_path: str = None) -> None:
        raise NotImplementedError("Eval.py 仅保留评估功能，不支持保存模型。")
    
    def load_model(self, model_path: str) -> None:
        """加载基座模型 + LoRA 适配器（保存目录只有适配器权重，不能直接当完整模型加载）"""
        print(f"【加载模型】基座 {self.model_name_hf} + LoRA: {model_path}")

        self.model, self.tokenizer = FastLanguageModel.from_pretrained(
            model_name=self.model_name_hf,
            max_seq_length=self.max_seq_length,
            dtype=None,
            load_in_4bit=self.load_in_4bit,
            local_files_only=True,
        )
        self.model = PeftModel.from_pretrained(self.model, model_path, is_trainable=False)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        FastLanguageModel.for_inference(self.model)
        self.is_trained = True
        print(f"✓ 基座 + LoRA 加载成功：{model_path}")



    @staticmethod
    def _metrics(ground_truth: List[int], pred_labels: List[int]) -> Dict[str, float]:
        """不打印的指标计算，用于唯一模板层面的辅助报告。"""
        tp = sum(1 for g, p in zip(ground_truth, pred_labels) if g == 1 and p == 1)
        tn = sum(1 for g, p in zip(ground_truth, pred_labels) if g == 0 and p == 0)
        fp = sum(1 for g, p in zip(ground_truth, pred_labels) if g == 0 and p == 1)
        fn = sum(1 for g, p in zip(ground_truth, pred_labels) if g == 1 and p == 0)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        return {"TN": tn, "FP": fp, "FN": fn, "TP": tp,
                "precision": precision, "recall": recall, "f1": f1}

    def evaluate_before_and_after_finetune(
        self,
        test_data: List[Tuple[str, int]],
        lora_model_path: str,
        max_test_samples: int = 500,
        output_dir: str = None
    ) -> Dict[str, Any]:
        """
        评估模型在微调前（原始基础模型）和微调后（LoRA）的性能对比。
        去重推理后按原始行映射回，指标在全量测试行上计算；同时给出唯一模板层面的参考指标。
        注意：此操作会重新加载模型权重，请确保显存充足。
        """
        if len(test_data) > max_test_samples and max_test_samples != -1:
            test_data = test_data[:max_test_samples]
            print(f"为加速评估，仅使用前 {max_test_samples} 条测试样本")

        texts = [item[0] for item in test_data]
        true_labels = [item[1] for item in test_data]

        if not texts:
            print("警告：测试数据为空，无法进行评估。")
            return {}

        first_idx = {}
        for i, text in enumerate(texts):
            first_idx.setdefault(text, i)
        unique_idxs = list(first_idx.values())
        unique_labels = [true_labels[i] for i in unique_idxs]

        # === 阶段 1：评估原始基础模型（未微调）===
        print("\n[1/2] 正在评估原始基础模型（Zero-shot）...")
        try:
            # 重新加载基座模型以确保无 LoRA 权重残留
            self._load_base_model()
            self.is_trained = False
            pred_before = self.predict(texts, desc_text="原始模型预测中")
            result_before=self.evaluate(true_labels, pred_before)  # 输出详细报告
            result_before_unique = self._metrics(unique_labels, [pred_before[i] for i in unique_idxs])

        except Exception as e:
            print(f"原始模型评估失败：{e}")
            exit(1)

        # === 阶段 2：评估微调后的 LoRA 模型 ===
        print("\n[2/2] 正在评估微调后的 LoRA 模型...")
        try:
            self.load_model(lora_model_path)
            pred_after = self.predict(texts, desc_text="LoRA 模型预测中")
            result_after=self.evaluate(true_labels, pred_after)  # 输出详细报告
            result_after_unique = self._metrics(unique_labels, [pred_after[i] for i in unique_idxs])
        except Exception as e:
            print(f"LoRA 模型评估失败：{e}")
            exit(1)

        # === 输出对比结果 ===
        print("\n" + "="*60)
        print("📊 微调前后性能对比报告")
        print(f"样本数量: {len(test_data)}")
        print(f"模型规模: {self.model_size}")
        print(f"LoRA 配置: r={self.config['lora_r']}, α={self.config['lora_alpha']}, dropout={self.config.get('lora_dropout', 0)}")
        print(f"唯一模板数: {len(unique_idxs)}（去重推理，指标已映射回全部 {len(texts)} 条测试行）")
        print("="*60 + "\n")

        # 前后的结果
        print("原始模型评估结果（全量测试行）:")
        print(result_before)
        print(f"原始模型唯一模板层面参考: {result_before_unique}")
        print("\n微调后 LoRA 模型评估结果（全量测试行）:")
        print(result_after)
        print(f"微调后唯一模板层面参考: {result_after_unique}")

        # 可选：将对比结果保存到文件
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            report_path = os.path.join(output_dir, f"{self.model_name}_evaluation_report.txt")
            with open(report_path, "a") as f:
                f.write("微调前后性能对比报告\n")
                f.write(f"数据集: {DATASET}\n")
                f.write(f"样本数量: {len(test_data)}\n")
                f.write(f"模型规模: {self.model_size}\n")
                f.write(f"LoRA 配置: r={self.config['lora_r']}, α={self.config['lora_alpha']}, dropout={self.config.get('lora_dropout', 0)}\n")
                f.write(f"唯一模板数: {len(unique_idxs)}，预测已映射回 {len(texts)} 条测试行\n")
                f.write("\n原始模型评估结果（全量测试行）:\n")
                f.write(str(result_before))
                f.write(f"\n原始模型唯一模板层面参考: {result_before_unique}")
                f.write("\n微调后 LoRA 模型评估结果（全量测试行）:\n")
                f.write(str(result_after))
                f.write(f"\n微调后唯一模板层面参考: {result_after_unique}\n")
            print(f"✓ 评估报告已保存至：{report_path}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='Qwen3 家族-LoRA 评估脚本（Unsloth 专用）')
    parser.add_argument('--model_size', type=str, choices=list(QWEN3_MODELS.keys()), help='模型规模')
    parser.add_argument('--sample_ratio', type=float, default=1, help='样本比例')
    parser.add_argument('--sample_method', type=str, default='template', choices=['random', 'time', 'template'], help='数据划分方式；需与训练时一致')
    parser.add_argument('--no_4bit', action='store_true', help='禁用 4-bit 量化')
    parser.add_argument('--max_test_samples', type=int, default=-1, help='最大评估样本数，-1 表示不限制')
    parser.add_argument('--output_dir', type=str, default='results', help='评估报告输出目录')
    parser.add_argument('--lora_model_path', type=str, default=None, help='LoRA 模型路径，默认使用配置中的路径')
    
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
    
    model_path = args.lora_model_path or os.path.join(
        "./checkpoints", DATASET, "ad", f"{QWEN3_MODELS[args.model_size]['model_name']}_final"
    )

    print(f"【评估模式】LoRA 模型路径：{model_path}")
    print(f"✓ 使用 {args.sample_ratio*100:.1f}% 的测试数据进行评估，划分方式：{args.sample_method}")
    _, test_data = BaseQwenModel.load_data(sample_ratio=args.sample_ratio, sample_method=args.sample_method)
    model.evaluate_before_and_after_finetune(
        test_data,
        model_path,
        max_test_samples=args.max_test_samples,
        output_dir=args.output_dir,
    )

if __name__ == "__main__":
    main()