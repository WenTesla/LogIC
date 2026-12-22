# 允许直接以 `python core/.../xxx.py` 运行
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import json
import os
import re
from typing import List, Tuple, Dict, Any
from tqdm import tqdm
from json_repair import repair_json

# 引入 vLLM 及 LoRA 相关请求类
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
from vllm.sampling_params import StructuredOutputsParams
from pydantic import BaseModel
from config import (
    DATASET,
    OLLAMA_MODEL_NAME, # 基础模型的 HF 路径或名字
    TEMPERATURE,
    TOP_P,
    SYSTEM_INSTRUCTION_V2,
    USER_INSTRUCTION_TEMPLATE_V2,
)
from core.prompts import Zero_Shot_System_Instruction, USER_INSTRUCTION_TEMPLATE, Spirit_System_Instruction
from core.models.base import BaseQwenModel


# class LogResult(BaseModel):
#     status: int
#     reason: str


class Qwen3_Eval(BaseQwenModel):

    def __init__(self, model_name: str, lora_path: str = None):
        super().__init__(model_name)
        self.model_name_hf = model_name
        self.lora_path = lora_path
        
        print(f"正在通过 vLLM 加载基础模型: {self.model_name_hf} ...")
        
        # 1. 根据是否传入 lora_path 决定 vLLM 的初始化方式
        if self.lora_path:
            print(f"检测到 LoRA 权重路径，正在开启 LoRA 动态加载支持: {self.lora_path}")
            self.llm = LLM(
                model=self.model_name_hf, 
                trust_remote_code=True,
                gpu_memory_utilization=0.9,
                enable_lora=True,    # <--- 开启 LoRA 支持
                max_lora_rank=64,     # <--- 填入微调时设置的最大 Rank (一般微调为 8, 16, 32, 64)
                enforce_eager=True,  # ← 禁用 CUDA Graph，牺牲部分性能换取兼容性
                # tokenizer_mode="slow"  # <--- 新增此行
            )
        else:
            print("未指定 LoRA 权重，将使用原始基础模型进行推理。")
            self.llm = LLM(
                model=self.model_name_hf, 
                trust_remote_code=True,
                gpu_memory_utilization=0.9,
                # tokenizer_mode="slow"  # <--- 新增此行
            )

    def train(self, train_data: List[Tuple[str, int]], **kwargs) -> None:
        raise NotImplementedError("Qwen3_Eval 仅用于评估，不支持训练")

    def save_model(self, model_path: str = None) -> None:
        raise NotImplementedError("Qwen3_Eval 不维护本地模型权重")

    def load_model(self, model_path: str) -> None:
        raise NotImplementedError("vLLM 已在初始化时加载，不支持动态 load_model")

    def ping(self):
        print(f"{self.model_name_hf} vLLM 引擎已就绪。")
    
    def predict(self, texts: List[str], enable_think: bool, desc_text: str = None) -> List[int]:
        """批量预测"""
        predictions = []
        all_messages = []
        
        for text in texts:
            messages = [
                # {"role": "system", "content": Spirit_System_Instruction},
                # {"role": "system", "content": Spirit_System_Instruction},
                {"role": "system", "content": Zero_Shot_System_Instruction},
                {"role": "user", "content": USER_INSTRUCTION_TEMPLATE.format(log_template_sequence=text)},
            ]
            all_messages.append(messages)

        # guided_decoding = GuidedDecodingParams(regex=r'\{"status": [01]\}')
        StructuredOutputsParams(
            json={
                "type": "object",
                "properties": {
                    "status": {
                        "type": "integer",
                        "enum": [0, 1]  # ⚠️ 注意：enum 对 integer 的支持取决于后端
                    }
                },
                "required": ["status"]  # ✅ 建议添加，确保字段必现
            }
        )

        sampling_params = SamplingParams(
            temperature=TEMPERATURE,
            top_p=TOP_P,
            max_tokens=1024 if enable_think else 32,
            # guided_decoding_backend="outlines",  # 或 "xgrammar"
            # guided_json=True,                    # 强制输出合法 JSON
            # guided_decoding=guided_decoding  # <--- 核心配置
            # StructuredOutputsParams=
        )

        print(desc_text if desc_text else "开始批量并发预测...")

        # 2. 如果配置了 LoRA，构建 LoRARequest 对象
        lora_request = None
        if self.lora_path:
            lora_request = LoRARequest(
                lora_name="eval_lora", 
                lora_int_id=1, 
                lora_path=self.lora_path
            )

        # 3. 推理执行 (按需挂载 LoRA) 
        outputs = self.llm.chat(
            messages=all_messages,
            sampling_params=sampling_params,
            lora_request=lora_request, # 如果为 None，则按原始模型处理
            use_tqdm=True
        )

        # 4. 解析结果
        for output in outputs:
            content = (output.outputs[0].text or "").strip()
            parsed = self.parse_json_response(content)

            if isinstance(parsed, dict) and "status" in parsed:
                try:
                    label = int(parsed["status"])
                except (TypeError, ValueError):
                    label = -1
            else:
                label = -1

            if label not in (0, 1):
                match = re.search(r"\b([01])\b", content)
                label = int(match.group(1)) if match else 0
                
            predictions.append(label)

        return predictions
    
    def predict_single(self, text: str, think: bool) -> Tuple[int, float]:
        preds = self.predict([text], enable_think=think)
        return preds[0], 1.0
    
    @staticmethod    
    def parse_json_response(response: str) -> Dict[str, Any]:
        try:
            return json.loads(response)
        except json.JSONDecodeError:
            repaired_json = repair_json(response)
            try:
                return json.loads(repaired_json)
            except json.JSONDecodeError:
                return {}

def main():
    parser = argparse.ArgumentParser(description="Qwen3 vLLM 评估脚本")
    parser.add_argument("--model_path", type=str, default=OLLAMA_MODEL_NAME, help="基础模型路径 (必填)")
    
    # 新增 LoRA 路径参数
    parser.add_argument("--lora_path", type=str, default=None, help="LoRA 权重文件夹路径。如果不填，则使用原始基础模型进行评估")
    
    parser.add_argument("--dataset", type=str, default=DATASET, help="评估数据集名称")
    parser.add_argument("--enthink", action="store_true", help="是否使用思考模型")
    parser.add_argument("--csv_path", type=str, default=None, help="评估数据 CSV 路径，默认 outputs/{DATASET}/grouped_logs.csv")
    parser.add_argument("--sample_ratio", type=float, default=1, help="数据抽样比例")
    parser.add_argument("--sample_method", type=str, default="time", choices=["time", "random"], help="数据划分方式")
    parser.add_argument("--output_dir", type=str, default="results", help="评估报告输出目录")
    args = parser.parse_args()

    # 初始化时传入 lora_path
    evaluator = Qwen3_Eval(model_name=args.model_path, lora_path=args.lora_path)
    evaluator.ping()

    csv_path = args.csv_path or os.path.join("outputs", args.dataset, "grouped_logs.csv")
    _, test_data = BaseQwenModel.load_data(
        csv_path=csv_path,
        sample_ratio=args.sample_ratio,
        sample_method=args.sample_method,
    )

    texts = [text for text, _ in test_data]
    ground_truth = [int(label) for _, label in test_data]
    
    mode_desc = f"使用 LoRA模型({args.lora_path}) 测试中" if args.lora_path else "使用 原始基础模型 测试中"
    pred_labels = evaluator.predict(texts, enable_think=args.enthink, desc_text=mode_desc)
    
    metrics = evaluator.evaluate(ground_truth, pred_labels)

    os.makedirs(args.output_dir, exist_ok=True)
    safe_model_name = args.model_path.replace("/", "_").replace(":", "-")
    # 如果是 lora 测试，报告文件名加上 lora 标识
    if args.lora_path:
        safe_model_name += "_lora"
        
    output_path = os.path.join(args.output_dir, f"{safe_model_name}_evaluation_report.txt")

    with open(output_path, "a", encoding="utf-8") as f:
        f.write(f"Base Model: {args.model_path}\n")
        if args.lora_path:
            f.write(f"LoRA Path: {args.lora_path}\n")
        f.write(f"Dataset: {DATASET}\n")
        f.write(f"Test Size: {len(test_data)}\n")
        f.write(json.dumps(metrics, ensure_ascii=False, indent=2))
        f.write("\n")

    print(f"评估完成，报告已保存到: {output_path}")

if __name__ == "__main__":
    main()