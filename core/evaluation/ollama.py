# 允许直接以 `python core/.../xxx.py` 运行
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse


from ollama import chat, ChatResponse
from ollama._types import ResponseError
from tqdm import tqdm
import json
from typing import List, Tuple, Dict, Any
import os   
import re
# from vllm import LLM, SamplingParams


from config import (
    DATASET,
    OLLAMA_MODEL_NAME,
    TEMPERATURE,
    TOP_P,
    SYSTEM_INSTRUCTION_V2,
    USER_INSTRUCTION_TEMPLATE_V2,
)
from core.prompts import Zero_Shot_System_Instruction, USER_INSTRUCTION_TEMPLATE,Spirit_System_Instruction,BGL_System_Instruction
from core.models.base import BaseQwenModel
from json_repair import repair_json


class Qwen3_Eval(BaseQwenModel):

    def __init__(self, model_name: str):
        super().__init__(model_name)
        self.model_name_hf = model_name

    def train(self, train_data: List[Tuple[str, int]], **kwargs) -> None:
        raise NotImplementedError("Qwen3_Eval 仅用于评估，不支持训练")

    def save_model(self, model_path: str = None) -> None:
        raise NotImplementedError("Qwen3_Eval 不维护本地模型权重")

    def load_model(self, model_path: str) -> None:
        raise NotImplementedError("Qwen3_Eval 通过 Ollama 在线推理，不支持本地加载")

    def ping(self):
        # 检查模型可用性
        try:
            chat(model=self.model_name_hf, messages=[{'role': 'user', 'content': 'ping'}])
            print(f"{self.model_name_hf} 模型连接检查通过。")
        except Exception as e:
            print(f"模型连接失败，请确认 Ollama 服务已启动且模型已拉取：{e}")
            return
    
    # 生成批量预测结果
    def predict(self, texts: List[str], enable_think: bool, desc_text: str = None) -> List[int]:
        """批量预测"""
        predictions = []
        tqdm_desc = desc_text if desc_text is not None else f"{self.model_name_hf} 预测中"
        
        for text in tqdm(texts, desc=tqdm_desc):
            pred_label, _ = self.predict_single(text, think=enable_think)
            predictions.append(pred_label)

        return predictions
    
    # 预测单条日志序列
    def predict_single(self, text: str, think: bool) -> Tuple[int, float]:
        messages = [
            # {"role": "system", "content": Zero_Shot_System_Instruction},
            {"role": "system", "content": BGL_System_Instruction},
            {"role": "user", "content": USER_INSTRUCTION_TEMPLATE.format(log_template_sequence=text)},
        ]

        try:
            response: ChatResponse = chat(
                model=self.model_name_hf,
                messages=messages,
                options={
                    "temperature": TEMPERATURE,
                    "top_p": TOP_P,
                    "num_predict": 1024 if think else 32,
                },
                stream=False,
                think=think,
                format="json",# 以json输出
            )
            # print(f"模型原始输出: {response.message.thinking}")
            content = (response.message.content or "").strip()
            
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

            return label, 1.0
        
        except ResponseError as e:
            print(f"Ollama 响应错误：{str(e)}")
            return 0, 0.0
        except Exception as e:
            print(f"未知错误：{str(e)}")
            return 0, 0.0
    
    # 解析模型输出的JSON结果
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

            

def main():
    parser = argparse.ArgumentParser(description="Qwen3 Ollama 评估脚本")
    parser.add_argument("--model_name", type=str, default=OLLAMA_MODEL_NAME, help="Ollama 模型名称")
    parser.add_argument("--dataset", type=str, default=DATASET, help="评估数据集名称")
    parser.add_argument("--enthink", action="store_true", help="是否使用思考模型")
    parser.add_argument("--csv_path", type=str, default=None, help="评估数据 CSV 路径，默认 outputs/{DATASET}/grouped_logs.csv")
    parser.add_argument("--sample_ratio", type=float, default=1, help="数据抽样比例")
    parser.add_argument("--sample_method", type=str, default="time", choices=["time", "random"], help="数据划分方式")
    parser.add_argument("--output_dir", type=str, default="results", help="评估报告输出目录")
    args = parser.parse_args()

    evaluator = Qwen3_Eval(model_name=args.model_name)
    evaluator.ping()

    csv_path = args.csv_path or os.path.join("outputs", args.dataset, "grouped_logs.csv")
    _, test_data = BaseQwenModel.load_data(
        csv_path=csv_path,
        sample_ratio=args.sample_ratio,
        sample_method=args.sample_method,
    )

    texts = [text for text, _ in test_data]
    ground_truth = [int(label) for _, label in test_data]
    pred_labels = evaluator.predict(texts, enable_think=args.enthink, desc_text="使用基准LLM进行测试")
    metrics = evaluator.evaluate(ground_truth, pred_labels)

    os.makedirs(args.output_dir, exist_ok=True)
    safe_model_name = args.model_name.replace("/", "_").replace(":", "-")
    output_path = os.path.join(args.output_dir, f"{safe_model_name}_evaluation_report.txt")

    with open(output_path, "a", encoding="utf-8") as f:
        f.write(f"Model: {args.model_name}\n")
        f.write(f"Dataset: {DATASET}\n")
        f.write(f"Test Size: {len(test_data)}\n")
        f.write(json.dumps(metrics, ensure_ascii=False, indent=2))
        f.write("\n")

    print(f"评估完成，报告已保存到: {output_path}")


if __name__ == "__main__":
    main()