#!/usr/bin/env python3
"""
在 v3c 训练集(train_combined_v2.json, 876 指令)基础上追加 v3d 的 10 条裸句终点样本:
  1. 用相同 SEED 复现 v3c 的指令选取(以 train_v3.json 前 1509 行为基准)
  2. 追加 v3d 新增的 10 条(按措辞识别)
  3. 检测 876 + 检测增广 876 + 指令 886 = 1762, 写回 train_combined_v2.json

用法: python append_v3d.py
"""

import json
import random
from pathlib import Path

import build_detection_aug as B

BASE = Path(__file__).parent
COMBINED = B.COMBINED
TRAIN_V3 = BASE / "train_v3.json"           # v3d: 1519 条
TRAIN_V3_OLD = BASE / "train_v3_1509.json"  # v3c: 前 1509 条
OUT = B.OUT

NEW_PHRASES = ["走到战术终点区域", "前往战术终点区域",
               "移动到战术终点区域", "走到战术终点位置"]


def main():
    v3_all = json.load(open(TRAIN_V3))
    v3_old = v3_all[:1509]
    with open(TRAIN_V3_OLD, "w", encoding="utf-8") as f:
        json.dump(v3_old, f, ensure_ascii=False, indent=1)

    # 新 10 条 = v3c 基准里没有、且措辞属于 v3d 新增族的行
    old_ins = set(x["conversations"][0]["content"].split("指令：")[1].split("\n")[0]
                  for x in v3_old)
    new_rows = [x for x in v3_all[1509:]
                if x["conversations"][0]["content"].split("指令：")[1].split("\n")[0]
                in NEW_PHRASES]
    assert len(new_rows) == 10, f"识别到 {len(new_rows)} 条新样本, 应为 10"

    # 复现 v3c 的选取: 同 SEED, 同调用顺序(先检测增广消耗随机流, 再指令抽样)
    rnd = random.Random(B.SEED)
    combined = json.load(open(COMBINED))
    det = [x for x in combined if x.get("image")]
    aug, n_flip = B.build_detection_aug(det, rnd)
    print(f"检测增广复现: +{len(aug)} 条 (含翻转 {n_flip} 条)")

    B.TRAIN_V3 = TRAIN_V3_OLD
    ins_old = B.select_instruction(rnd)
    print(f"v3c 指令选取复现: {len(ins_old)} 条")
    # 校验复现正确性: v3c 选取中这些措辞计数应与当时一致
    def cnt(rows, phrase):
        return sum(1 for x in rows
                   if x["conversations"][0]["content"].split("指令：")[1].split("\n")[0] == phrase)
    for p, expect in [("走到战术终点区域", 4), ("机器狗走到战术终点区域", 4),
                      ("四足机器狗走到战术终点区域", 2), ("四足机器狗冲向终点", 1)]:
        assert cnt(ins_old, p) == expect, f"复现偏差: {p} = {cnt(ins_old, p)} != {expect}"

    final_ins = ins_old + new_rows
    final = det + aug + final_ins
    rnd.shuffle(final)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(final, f, ensure_ascii=False, indent=1)
    print(f"train_combined_v2.json: {len(final)} 条 "
          f"(检测 {len(det)+len(aug)} : 指令 {len(final_ins)}) -> {OUT}")
    for p in NEW_PHRASES:
        print(f"  {p}: {cnt(final_ins, p)} 行")


if __name__ == "__main__":
    main()
