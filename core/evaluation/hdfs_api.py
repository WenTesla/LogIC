# 允许直接以 `python core/.../xxx.py` 运行
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

"""Default: one live request. --all evaluates distinct inputs and maps predictions back."""
import argparse
import csv
import json
import os
from urllib.request import Request, urlopen

from core.prompts import HDFS_System_Instruction

from config import HDFS_OUTPUT_ROOT as ROOT


def payload(text):
    return dict(model="deepseek-flash", thinking={"type": "disabled"},
                temperature=0, max_tokens=32, response_format={"type": "json_object"},
                messages=[{"role": "system", "content": HDFS_System_Instruction},
                          {"role": "user", "content": text}])


def predict(text, key):
    req = Request("https://api.deepseek.com/v1/chat/completions",
                  json.dumps(payload(text)).encode(),
                  {"Content-Type": "application/json", "Authorization": "Bearer " + key})
    with urlopen(req, timeout=60) as response:
        result = json.load(response)
    obj = json.loads(result["choices"][0]["message"]["content"])
    if (not isinstance(obj, dict) or set(obj) != {"status"}
            or type(obj["status"]) is not int or obj["status"] not in (0, 1)):
        raise ValueError("Invalid status response")
    print(obj, result.get("usage"))
    return obj["status"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--v2", action="store_true")
    args = parser.parse_args()
    global HDFS_System_Instruction
    if args.v2:
        from core.prompts import HDFS_System_Instruction_V2
        HDFS_System_Instruction = HDFS_System_Instruction_V2
    key = os.getenv("DEEPSEEK_API_KEY")
    cache = {}
    with (ROOT / "grouped_logs.csv").open(encoding="utf-8-sig", newline="") as src:
        rows = csv.DictReader(src)
        if args.dry_run:
            for i, row in enumerate(rows, 1):
                text = row["Templates"]
                if text not in cache:
                    cache[text] = len(json.dumps(payload(text)))
            print(i, "rows,", len(cache), "requests,", sum(cache.values()), "JSON chars")
            return
        if not key:
            parser.error("Missing DEEPSEEK_API_KEY")
        if not args.all:
            predict(next(rows)["Templates"], key)
            return
        with (ROOT / ("deepseek_v2_predictions.csv" if args.v2 else "deepseek_predictions.csv")).open("x", newline="", encoding="utf8") as out:
            writer = csv.writer(out)
            writer.writerow(["row_index", "Label", "status"])
            for i, row in enumerate(rows):
                text = row["Templates"]
                if text not in cache:
                    cache[text] = predict(text, key)
                writer.writerow([i, row["Label"], cache[text]])


if __name__ == "__main__":
    main()
