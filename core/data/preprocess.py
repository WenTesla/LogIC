# 允许直接以 `python core/.../xxx.py` 运行
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

"""日志解析后的分组脚本（与 LogCo/Preprocess.py 对齐）。

输入: inputs/{DATASET}/structured.csv
输出: outputs/{DATASET}/grouped_logs.csv（列：regex_contents / Templates / Label）

本脚本只需要 pandas / numpy / tqdm，不依赖 GPU，也不涉及微调。
环境变量：
  DATASET       数据集（BGL/HDFS/Spirit/Thunderbird/Hadoop，默认取 config.py）
  INPUT_DIR     结构化日志目录，默认 ./inputs/{DATASET}
  OUTPUT_DIR    分组输出目录，默认 ./outputs/{DATASET}
  WINDOW_SIZE   窗口大小，默认 60
  STEP_SIZE     步长，默认 60（与窗口相同即非重叠，避免标签泄漏）
  GROUP_TYPE    fixed/time/session，不设置时按数据集自动选择
  HDFS_LABEL_FILE  HDFS 会话分组所需的 anomaly_label.csv 路径
"""
import os
import glob
from collections import defaultdict
from datetime import datetime

import pandas as pd
from tqdm import tqdm

from utils.base import logger, parse_args, BGL_regex


# 加载HDFS标签文件，返回一个字典，键为BlockId，值为标签（0或1）
def load_label_file(path: str | None = None) -> defaultdict:
    candidates = [
        path,
        os.getenv("HDFS_LABEL_FILE"),
        "../Datasets/HDFS/preprocessed/anomaly_label.csv",  # LogCo 原路径
        "../Log/Datasets/Datasets/HDFS/preprocessed/anomaly_label.csv",  # 本机 Datasets 位置
        os.path.join("inputs", "HDFS", "anomaly_label.csv"),
    ]
    label_path = next((p for p in candidates if p and os.path.isfile(p)), None)
    if label_path is None:
        raise FileNotFoundError(
            "未找到 HDFS 标签文件 anomaly_label.csv，请设置环境变量 HDFS_LABEL_FILE 指向它。"
        )

    blk_label_dict = defaultdict()
    blk_df = pd.read_csv(label_path, engine="c", memory_map=True)
    for _, row in tqdm(blk_df.iterrows()):
        blk_label_dict[row["BlockId"]] = 1 if row["Label"] == "Anomaly" else 0
    print(f"加载标签文件 {label_path} 完成, 共 {len(blk_label_dict)} 个 BlockId 标签.")
    return blk_label_dict


def group_logs(
    structured_log_file: str,
    window_size: int,
    step_size: int,
    output_dir: str,
    group_type: str = "fixed",
):
    # 读取结构化日志文件
    structured_log = pd.read_csv(structured_log_file, engine="c", memory_map=True)
    logger.info(f"已加载结构化日志文件: {structured_log_file}, 共 {len(structured_log)} 条日志")
    # 分组的数据
    grouped_data = []
    total_logs = len(structured_log)

    if group_type == "fixed":  # 固定的滑动窗口
        if "Label" not in structured_log.columns:
            raise ValueError(
                "structured.csv 缺少 Label 列，无法用 fixed 模式分组；"
                "HDFS 请使用 GROUP_TYPE=session（按 BlockId 分组并从 anomaly_label.csv 取标签）。"
            )
        logger.info(f"按固定滑动窗口分组日志中,窗口大小: {window_size}, 步长: {step_size}")
        for start_idx in tqdm(
            range(0, total_logs - window_size + 1, step_size),
            desc="按滑动窗口分组日志中",
        ):
            window = structured_log.iloc[start_idx:start_idx + window_size]
            template = list(set(window["EventTemplate"].tolist()))  # 去重后的模板列表
            label = 1 if window["Label"].apply(
                lambda x: str(x).strip() not in ["-", "0"]
            ).any() else 0  # 窗口内有异常则标记为异常
            contents = window["Content"].tolist()  # 窗口内的日志内容列表
            regex_contents = [BGL_regex(content) for content in contents]  # 正则化
            regex_contents = list(set(regex_contents))  # 去重
            grouped_data.append((regex_contents, template, label))

    elif group_type == "time":  # 时间窗口分组
        logger.info(f"按时间窗口分组日志中,单位为s,窗口大小: {window_size}s")
        current_window = []
        current_start_time = None
        for idx, row in tqdm(
            structured_log.iterrows(), total=total_logs, desc="按时间窗口分组日志中"
        ):
            # 解析时间字符串为时间戳
            log_time = int(datetime.strptime(row["Time"], "%Y-%m-%d-%H.%M.%S.%f").timestamp())
            if current_start_time is None:
                current_start_time = log_time
            if log_time - current_start_time <= window_size:
                current_window.append(row)
            else:
                if current_window:
                    window_df = pd.DataFrame(current_window)
                    event_ids = window_df["EventId"].tolist()
                    times = window_df["Time"].tolist()
                    components = window_df["Component"].tolist()
                    contents = window_df["Content"].tolist()
                    label = 1 if window_df["Label"].any() else 0
                    grouped_data.append((event_ids, times, components, contents, label))
                current_window = [row]
                current_start_time = log_time
        # 处理最后一个窗口
        if current_window:
            window_df = pd.DataFrame(current_window)
            event_ids = window_df["EventId"].tolist()
            times = window_df["Time"].tolist()
            components = window_df["Component"].tolist()
            contents = window_df["Content"].tolist()
            label = 1 if window_df["Label"].any() else 0
            grouped_data.append((event_ids, times, components, contents, label))

    elif group_type == "session":  # HDFS 按会话(BlockId)分组
        logger.info("按会话分组日志中,根据 BlockId 分组 HDFS 日志")
        # 加载标签
        blk_label_dict = load_label_file()
        pattern = r"(blk_-?\d+)"
        df = structured_log.copy()
        df["blkIds"] = df["Content"].str.findall(pattern)
        df_exploded = df.explode("blkIds").dropna(subset=["blkIds"])
        # 保留 block 内事件顺序与重复次数：不再按 (EventId, blkIds) 去重
        max_events = int(os.getenv("HDFS_MAX_EVENTS", "64"))
        # 构建字典
        data_dict = defaultdict(list)
        for _, r in df_exploded.iterrows():
            data_dict[r["blkIds"]].append((r["Content"], r["EventTemplate"]))
        print(f"共识别出 {len(data_dict)} 个唯一的 BlockId")
        truncated = 0
        for blk_id, events in tqdm(data_dict.items(), desc="构建分组DataFrame中"):
            if len(events) > max_events:
                truncated += 1
            events = events[:max_events]
            contents = [BGL_regex(event[0]) for event in events]
            templates = [event[1] for event in events]  # 有序、保留重复
            labels = blk_label_dict.get(blk_id, None)
            grouped_data.append((contents, templates, labels))
        if truncated:
            print(f"有 {truncated} 个 Block 事件数超过 {max_events}，已截断")
    else:
        raise ValueError(f"未知分组方式: {group_type}，可选 fixed/time/session")

    # 保存分组结果
    grouped_log_df = pd.DataFrame(
        grouped_data,
        columns=["regex_contents", "Templates", "Label"],
    )
    output_path = os.path.join(output_dir, "grouped_logs.csv")

    grouped_log_df.to_csv(
        output_path,
        index=True,
        chunksize=100_000,
        encoding="utf-8",
    )
    print(f"分组日志已保存至: {output_path}")
    logger.info(f"分组后日志总数: {len(grouped_log_df)}")
    logger.info(f"异常日志数: {grouped_log_df['Label'].sum()}")
    logger.info(f"正常日志数: {len(grouped_log_df)-grouped_log_df['Label'].sum()}")
    logger.info(f"异常比例: {grouped_log_df['Label'].sum()/len(grouped_log_df):.4f}")
    return grouped_log_df


if __name__ == "__main__":
    # 解析命令行参数（环境变量驱动，与 LogCo 一致）
    args = parse_args()
    if args.DATASET == "Hadoop":
        from utils.hadoop import prepare
        prepare(args.input_dir, args.output_dir)
        raise SystemExit(0)
    structured_file = os.path.join(args.input_dir, "structured.csv")
    if not os.path.isfile(structured_file):
        candidates = sorted(glob.glob(os.path.join(args.input_dir, "*.log_structured.csv")))
        if candidates:
            structured_file = candidates[0]
            logger.warning(f"未找到 structured.csv，改用: {structured_file}")
        else:
            raise FileNotFoundError(
                f"在 {args.input_dir} 下未找到 structured.csv 或 *.log_structured.csv"
            )
    os.makedirs(args.output_dir, exist_ok=True)

    # 与 LogCo 保持一致：默认 fixed 滑窗；HDFS 无行级 Label 列，按 BlockId 会话分组
    group_type = args.group_type or ("session" if args.DATASET == "HDFS" else "fixed")
    group_logs(
        structured_log_file=structured_file,
        window_size=args.window_size,
        step_size=args.step_size,
        output_dir=args.output_dir,
        group_type=group_type,
    )
