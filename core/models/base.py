# -*- coding: utf-8 -*-
# 允许直接以 `python core/.../xxx.py` 运行
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

"""
模型基础类，统一接口
"""

import os
import pickle
from abc import ABC, abstractmethod
from typing import List, Tuple, Dict, Any
import pandas as pd
from sklearn.model_selection import train_test_split
import re
import json
import random
from config import DATASET

class BaseQwenModel(ABC):
    
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.model = None
        self.is_trained = False
        
    @abstractmethod
    def train(self, train_data: List[Tuple[str, int]], **kwargs) -> None:
            """训练模型（支持unsloth等微调方式）"""
            pass
    
    
    @abstractmethod
    def save_model(self, model_path: str = None) -> None:
        """保存模型到文件"""
        pass
    
    @abstractmethod
    def load_model(self, model_path: str) -> None:
        """从文件加载模型"""
        pass
    
    # 统计函数,统计文本的Token数，包含总Token数、平均Token数、最大Token数、最小Token数等
    @staticmethod
    def count_tokens(data: List[Tuple[str, int]]) -> Dict[str, Any]:
        """统计文本的Token数，包含总Token数、平均Token数、最大Token数、最小Token数等"""
        token_counts = [len(text.split()) for text, _ in data]
        total_tokens = sum(token_counts)
        avg_tokens = total_tokens / len(token_counts) if token_counts else 0
        max_tokens = max(token_counts) if token_counts else 0
        min_tokens = min(token_counts) if token_counts else 0
        
        print(f"文本Token统计: 总Token数: {total_tokens}, 平均Token数: {avg_tokens:.2f}, 最大Token数: {max_tokens}, 最小Token数: {min_tokens}")
        return {
            "total_tokens": total_tokens,
            "avg_tokens": avg_tokens,
            "max_tokens": max_tokens,
            "min_tokens": min_tokens
    }

    @staticmethod
    def load_data(csv_path: str = os.path.join("outputs", DATASET, "grouped_logs.csv"),sample_ratio=1,sample_method="time") -> Tuple[List[Tuple[str, int]], List[Tuple[str, int]]]:
        """加载训练和测试数据

        Args:
            csv_path: CSV文件路径（默认 outputs/{DATASET}/grouped_logs.csv，由 core/data/preprocess.py 生成）
            sample_ratio: 数据集比例（默认认为1，即使用全部数据）
            sample_method: 数据抽样方法（默认认为time，可选random）
        """
        train_data, test_data = [], []
        if os.path.exists(csv_path):
            print(f"从CSV文件加载数据: {csv_path}")
            df = pd.read_csv(csv_path)
            # 如果指定了比例，随机抽取部分数据
            if sample_ratio < 1.0:
                df = df.sample(frac=sample_ratio, random_state=42).reset_index(drop=True)
                print(f"抽样完成，使用了原始数据的 {sample_ratio*100:.1f}%")
            # 检查数据格式
            if 'Templates' in df.columns and 'Label' in df.columns:
                # 数据去重(可选)
                # df = df.drop_duplicates(subset=['Templates', 'Label']).reset_index(drop=True)

                # 将DataFrame转换为元组列表
                data = [(row['Templates'], row['Label']) for _, row in df.iterrows()]
                
                # 将所有的image替换为空
                # data = [(re.sub(r'image', '', text), label) for text, label in data]

                # 如果是随机采样，使用30%作为测试集
                if sample_method == "random":
                    train_data, test_data = train_test_split(
                        data, 
                        test_size=0.3, 
                        random_state=42, 
                        stratify=[label for _, label in data]
                    )
                    print(f"随机划分数据，训练集占70%，测试集占30%")
                elif sample_method == "time":
                    # 按时间顺序划分训练集和测试集，前70%作为训练集，后30%作为测试集
                    split_index = int(0.7 * len(data))
                    train_data = data[:split_index]
                    test_data = data[split_index:]
                    print(f"按时间顺序划分数据，训练集占70%，测试集占30%")
                elif sample_method == "template":
                    # 按唯一模板划分：同一模板不会同时进入训练集和测试集。
                    # HDFS 99.97% 的分组是重复的，随机划分会让测试模板几乎全部出现在训练集里。
                    unique_texts = list(dict.fromkeys(text for text, _ in data))
                    train_texts, test_texts = train_test_split(
                        unique_texts, test_size=0.3, random_state=42
                    )
                    train_text_set, test_text_set = set(train_texts), set(test_texts)
                    train_data = [item for item in data if item[0] in train_text_set]
                    test_data = [item for item in data if item[0] in test_text_set]
                    print(f"按唯一模板划分数据：训练集覆盖 {len(train_text_set)} 个模板，测试集覆盖 {len(test_text_set)} 个模板（两组模板不重叠）")
                else:
                    raise ValueError(f"未知的采样方法: {sample_method}")
                
                # 可选：训练集去重
                print(f"原始的训练数据量: {len(train_data)}，测试数据量: {len(test_data)}")
                train_data = list(set(train_data))
                print(f"训练数据量: {len(train_data)}，训练集中正负样本比例: {sum(1 for _, label in train_data if label == 1)}/{sum(1 for _, label in train_data if label == 0)}")
                print(f"测试数据量: {len(test_data)}，测试集中正负样本比例: {sum(1 for _, label in test_data if label == 1)}/{sum(1 for _, label in test_data if label == 0)}")
                BaseQwenModel.count_tokens(train_data)
                BaseQwenModel.count_tokens(test_data)
                return train_data, test_data
            else:
                print(f"CSV文件格式不正确，缺少'Templates'或'Label'列")
        return train_data, test_data

    def clean_data(self, data: List[Tuple[str, int]]) -> List[Tuple[str, int]]:
        """清洗数据，去除无效样本"""
        cleaned_data = []
        for text, label in data:
            # 去除<image>标签
            text = re.sub(r'<image>', '', text)
            # 去除image这个单词
            text = re.sub(r'image', '', text)
            cleaned_data.append((text, label))
        return cleaned_data
    
    def evaluate(self, ground_truth: List[int], pred_labels: List[int]) -> Dict[str, float]:
        
        """评估指标-异常检测"""
        TN = sum(1 for gt, pred in zip(ground_truth, pred_labels) if gt == 0 and pred == 0)
        FP = sum(1 for gt, pred in zip(ground_truth, pred_labels) if gt == 0 and pred == 1)
        FN = sum(1 for gt, pred in zip(ground_truth, pred_labels) if gt == 1 and pred == 0)
        TP = sum(1 for gt, pred in zip(ground_truth, pred_labels) if gt == 1 and pred == 1)

        precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
        recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        
        print(f"\n评估结果 TP:{TP}, TN:{TN}, FP:{FP}, FN:{FN}")
        print(f"精确率: {precision:.4f}, 召回率: {recall:.4f}, F1分数: {f1:.4f}")
        return {
            "TN": TN,
            "FP": FP,
            "FN": FN,
            "TP": TP,
            "precision": precision,
            "recall": recall,
            "f1": f1
        }
    
    @staticmethod
    def load_content(jsonl_path: str = os.path.join("data",DATASET,"cot_dataset_deepseek.jsonl"),sample_ratio=1) -> List[Tuple[str, str]]:
        """从JSONL文件加载内容和Cot"""
        data = []
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    item = json.loads(line.strip())
                    content = item.get('content', '')
                    label = item.get('cot', '')
                    data.append((content, label))
                except json.JSONDecodeError:
                    print(f"无法解析JSON行: {line.strip()}")
        # 抽样
        if sample_ratio < 1.0:
            data = random.sample(data, int(len(data) * sample_ratio))
            print(f"抽样完成，使用了原始数据的 {sample_ratio*100:.1f}%")
        print(f"从JSONL文件加载完成，样本数量: {len(data)}")
        return data
    
if __name__ == "__main__":
    # 测试数据加载功能
    train_data, test_data = BaseQwenModel.load_data()
    print(f"加载完成，训练数据量: {len(train_data)}, 测试数据量: {len(test_data)}")