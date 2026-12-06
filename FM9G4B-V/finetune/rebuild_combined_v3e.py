#!/usr/bin/env python3
"""
v3e 训练集重建: 在 v4 训练集基础上按 id 映射更新 + 追加官方句
  1. 取当前 train_combined_v2.json 的 886 条指令样本, 按 id 从新 train_v3.json
     取回对应行(v3e 对其中部分行做了规则值变换, 内容已更新)
  2. 追加 v3e 新增的 14 条官方句样本(新 train_v3.json 中 index >= 1519)
  3. 检测样本(876)保持不变, 打乱后写回 train_combined_v2.json

用法: python rebuild_combined_v3e.py
"""

import json
import random
import re
from pathlib import Path

BASE = Path(__file__).parent
COMBINED = BASE / "multi_object_dataset_jiuge" / "train_combined_v2.json"
TRAIN_V3 = BASE / "train_v3.json"
OLD_LEN = 1519  # v3d 时的 train_v3 长度, v3e 新增行 index 从这里开始

OFFICIAL_SENTENCES = [
    "四足机器狗巡线出发到战术拐角区", "导航穿越战术拐角区",
    "到达军用手电筒所在的物资存储点", "抓取军用手电筒", "到达战术终点",
]

NUM_RE = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)(?![\d.])")


def ins_of(x):
    return x["conversations"][0]["content"].split("指令：")[1].split("\n")[0]


def main():
    combined = json.load(open(COMBINED))
    v3 = json.load(open(TRAIN_V3))
    det = [x for x in combined if x.get("image")]
    ins_old = [x for x in combined if not x.get("image")]
    print(f"当前 combined: 检测 {len(det)} + 指令 {len(ins_old)}; 新 train_v3: {len(v3)}")

    v3_by_id = {x["id"]: x for x in v3}
    missing = [x["id"] for x in ins_old if x["id"] not in v3_by_id]
    assert not missing, f"旧指令样本在新 train_v3 中缺失 {len(missing)} 条: {missing[:3]}"

    updated = [v3_by_id[x["id"]] for x in ins_old]

    new_rows = []
    for x in v3:
        m = re.match(r"v3_(\d{4})_", x["id"])
        if m and int(m.group(1)) >= OLD_LEN:
            new_rows.append(x)
    assert len(new_rows) == 14, f"官方句新行 {len(new_rows)} != 14"

    final_ins = updated + new_rows
    final = det + final_ins
    random.Random(47).shuffle(final)
    with open(COMBINED, "w", encoding="utf-8") as f:
        json.dump(final, f, ensure_ascii=False, indent=1)
    print(f"train_combined_v2.json: {len(final)} 条 (检测 {len(det)} : 指令 {len(final_ins)})")

    # 统计
    print("官方句行数:")
    for s in OFFICIAL_SENTENCES:
        print(f"  {s}: {sum(1 for x in final_ins if ins_of(x) == s)}")
    nav_rows = [x for x in final_ins
                if json.loads(x["conversations"][1]["content"]).get("task") == "nav"]
    n_std = 0
    for x in nav_rows:
        m = re.search(r"规则：.*", x["conversations"][0]["content"])
        nums = [float(v) for v in NUM_RE.findall(m.group(0))]
        if nums[:2] == [0.0, 1.57]:
            n_std += 1
    print(f"所选指令 nav 行: {len(nav_rows)}, 规则 (0,1.57): {n_std} ({n_std/len(nav_rows):.1%})")


if __name__ == "__main__":
    main()
