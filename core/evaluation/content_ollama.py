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
# from vllm import LLM, SamplingParams


from config import (
    DATASET,
    OLLAMA_MODEL_NAME,
    TEMPERATURE,
    TOP_P,
)
from core.prompts import EVAL_SYSTEM_INSTRUCTION, EVAL_USER_INSTRUCTION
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
    
    # 生成批量评分结果
    def predict(self, items: List[Tuple[str, str]], enable_think: bool, desc_text: str = None) -> List[Dict[str, Any]]:
        """批量评分"""
        predictions: List[Dict[str, Any]] = []
        tqdm_desc = desc_text if desc_text is not None else f"{self.model_name_hf} 预测中"
        
        for content, cot in tqdm(items, desc=tqdm_desc):
            pred = self.predict_single(content=content, cot=cot, think=enable_think)
            predictions.append(pred)

        return predictions

    @staticmethod
    def _format_eval_user_prompt(content: str, cot: str) -> str:
        """将模板中的双大括号占位符转换为 format 可用占位符。"""
        template = EVAL_USER_INSTRUCTION.replace("{{content}}", "{content}").replace("{{cot}}", "{cot}")
        return template.format(content=content, cot=cot)

    @staticmethod
    def _normalize_score(value: Any) -> int:
        """将分数规范到 1-5；非法值回退为 1。"""
        try:
            score = int(float(value))
        except (TypeError, ValueError):
            return 1
        return max(1, min(5, score))

    @classmethod
    def _normalize_eval_result(cls, parsed: Dict[str, Any]) -> Dict[str, Any]:
        """规范化评估输出字段，保证下游统计稳定。"""
        if not isinstance(parsed, dict):
            return {}

        reasoning_value = parsed.get("reasoning_ability")
        if reasoning_value is None:
            reasoning_value = parsed.get("reasoning ability")
        if reasoning_value is None:
            reasoning_value = parsed.get("reasoningAbility")

        brief = parsed.get("brief_justification")
        if brief is None:
            brief = parsed.get("justification", "")

        return {
            "usefulness": cls._normalize_score(parsed.get("usefulness")),
            "readability": cls._normalize_score(parsed.get("readability")),
            "reasoning_ability": cls._normalize_score(reasoning_value),
            "brief_justification": str(brief).strip(),
        }
    
    # 预测单条解释文本评分
    def predict_single(self, content: str, cot: str, think: bool) -> Dict[str, Any]:
        messages = [
            {"role": "system", "content": EVAL_SYSTEM_INSTRUCTION},
            {"role": "user", "content": self._format_eval_user_prompt(content=content, cot=cot)},
        ]

        try:
            response: ChatResponse = chat(
                model=self.model_name_hf,
                messages=messages,
                options={
                    "temperature": TEMPERATURE,
                    "top_p": TOP_P,
                    "num_predict": 1024 if think else 256,
                },
                stream=False,
                think=think,
                format="json",# 以json输出
            )
            # print(f"模型原始输出: {response.message.thinking}")
            content = (response.message.content or "").strip()
            
            parsed = self.parse_json_response(content)
            normalized = self._normalize_eval_result(parsed)
            return normalized
        
        except ResponseError as e:
            print(f"Ollama 响应错误：{str(e)}")
            return {}
        except Exception as e:
            print(f"未知错误：{str(e)}")
            return {}
    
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
    parser.add_argument("--jsonl_path", type=str, default=os.path.join("data", DATASET, "cot_dataset.jsonl"), help="评估数据 JSONL 路径")
    parser.add_argument("--sample_ratio", type=float, default=1, help="数据抽样比例")
    parser.add_argument("--sample_method", type=str, default="time", choices=["time", "random"], help="数据划分方式")
    parser.add_argument("--output_dir", type=str, default="results", help="评估报告输出目录")
    args = parser.parse_args()

    evaluator = Qwen3_Eval(model_name=args.model_name)
    evaluator.ping()

    test_data = BaseQwenModel.load_content(
        jsonl_path=args.jsonl_path,
        sample_ratio=args.sample_ratio
    )


    pred_results = evaluator.predict(test_data, enable_think=args.enthink, desc_text="使用基准LLM进行评分")

    valid_results = [r for r in pred_results if isinstance(r, dict) and all(k in r for k in ("usefulness", "readability", "reasoning_ability"))]
    failed_count = len(pred_results) - len(valid_results)

    if valid_results:
        avg_usefulness = sum(r["usefulness"] for r in valid_results) / len(valid_results)
        avg_readability = sum(r["readability"] for r in valid_results) / len(valid_results)
        avg_reasoning_ability = sum(r["reasoning_ability"] for r in valid_results) / len(valid_results)
    else:
        avg_usefulness = 0.0
        avg_readability = 0.0
        avg_reasoning_ability = 0.0

    metrics = {
        "avg_usefulness": round(avg_usefulness, 4),
        "avg_readability": round(avg_readability, 4),
        "avg_reasoning_ability": round(avg_reasoning_ability, 4),
        "valid_samples": len(valid_results),
        "failed_samples": failed_count,
    }

    os.makedirs(args.output_dir, exist_ok=True)
    safe_model_name = args.model_name.replace("/", "_").replace(":", "-")
    output_path = os.path.join(args.output_dir, f"{safe_model_name}_evaluation_report.txt")

    with open(output_path, "a", encoding="utf-8") as f:
        f.write(f"Path:{args.jsonl_path}\n")
        f.write(f"Model: {args.model_name}\n")
        f.write(f"Dataset: {DATASET}\n")
        f.write(f"Test Size: {len(test_data)}\n")
        f.write(json.dumps(metrics, ensure_ascii=False, indent=2))
        f.write("\n")

    print(f"评估完成，报告已保存到: {output_path}")


if __name__ == "__main__":
    main()