#!/usr/bin/env python3
"""
train_v2.xlsx 第四轮补丁 (v3d):

强化 "走到战术终点区域" 裸句形态(不带主语时模型误输出拐角区):
  走到战术终点区域 +4 / 前往战术终点区域 +2 / 移动到战术终点区域 +2 / 走到战术终点位置 +2
共 10 行, 变体列组合(role/nav_kb/rule/mat)刻意分散, 规则句全部用变换值。

用法: python patch_train_v3d.py [--skip_write]
"""

import json
import re
import random
import argparse
from pathlib import Path

import openpyxl

BASE = Path(__file__).parent
XLSX = Path("/home/jzai/Downloads/train_v2.xlsx")
TRAIN_V3 = BASE / "train_v3.json"

SEED = 45

FAMILY = [("走到战术终点区域", 4), ("前往战术终点区域", 2),
          ("移动到战术终点区域", 2), ("走到战术终点位置", 2)]

END_COORDS = [(2.86, 8.24), (2.82, 8.28)]
END_YAW_POOL = [0.5, 0.78, 1.0, 3.14]
OTHER_YAW_POOL = [1.0, 1.2, 2.0, 2.5, 3.0]

NUM_RE = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)(?![\d.])")


def extract_rule_yaws(rule_text):
    nums = NUM_RE.findall(rule_text)
    assert len(nums) >= 2, f"规则句数字解析失败: {rule_text}"
    return float(nums[0]), float(nums[1])


def replace_rule_yaws(rule_text, new_end, new_other):
    nums = NUM_RE.findall(rule_text)
    result = rule_text
    result = result.replace(nums[1], str(new_other), 1)
    result = result.replace(nums[0], str(new_end), 1)
    return result


def build_family_rows(rows, rnd):
    pool = {}
    for r in rows:
        for col in ("role_prompt", "nav_kb", "materials", "rule", "output_format"):
            pool.setdefault(col, [])
            if r[col] not in pool[col]:
                pool[col].append(r[col])

    standard_rules = [r for r in pool["rule"] if extract_rule_yaws(r) == (0.0, 1.57)]
    standard_kb = [r for r in pool["nav_kb"] if "2.86" in r]
    jitter_kb = [r for r in pool["nav_kb"] if "2.82" in r]
    assert standard_rules and standard_kb and jitter_kb, "变体池缺失"

    def idx_of(col, val, idx_col):
        for r in rows:
            if r[col] == val:
                return r[idx_col]
        return 0

    total = sum(n for _, n in FAMILY)
    use_std_kb = [i % 2 == 0 for i in range(total)]     # 一半标准坐标 / 一半抖动坐标

    new_rows = []
    i = 0
    for phrase, n in FAMILY:
        for _ in range(n):
            # 规则句全部用变换值
            base_rule = rnd.choice(standard_rules)
            new_end = rnd.choice(END_YAW_POOL)
            new_other = rnd.choice([v for v in OTHER_YAW_POOL if v != new_end])
            rule = replace_rule_yaws(base_rule, new_end, new_other)
            yaw = new_end

            i += 1
            use_kb = rnd.choice(standard_kb) if use_std_kb[i - 1] else rnd.choice(jitter_kb)
            ex, ey = (2.86, 8.24) if "2.86" in use_kb else (2.82, 8.28)
            role = rnd.choice(pool["role_prompt"])
            materials = rnd.choice(pool["materials"])
            output_format = rnd.choice(pool["output_format"])
            assistant = json.dumps(
                {"task": "nav", "x": ex, "y": ey, "yaw": yaw}, ensure_ascii=False)
            new_rows.append({
                "role_prompt": role, "nav_kb": use_kb, "materials": materials,
                "rule": rule, "instruction": "指令：" + phrase,
                "output_format": output_format, "assistant": assistant,
                "nav_x": ex, "nav_y": ey, "nav_yaw": yaw, "task": "nav",
                "role_idx": idx_of("role_prompt", role, "role_idx"),
                "rule_idx": idx_of("rule", rule, "rule_idx"),
                "nav_idx": idx_of("nav_kb", use_kb, "nav_idx"),
                "mat_idx": idx_of("materials", materials, "mat_idx"),
            })
    return new_rows


def validate(rows):
    errors = []
    for i, r in enumerate(rows):
        if "指令：" not in r["instruction"]:
            errors.append((i, "instruction 缺前缀"))
        try:
            pred = json.loads(r["assistant"])
        except Exception:
            errors.append((i, "assistant 非法 JSON", r["assistant"]))
            continue
        user = "\n".join([r["role_prompt"], r["nav_kb"], r["materials"], r["rule"],
                          r["instruction"], r["output_format"]])
        if r["task"] == "nav":
            ev, ov = extract_rule_yaws(r["rule"])
            is_end = any(abs(r["nav_x"] - ex) < 0.02 and abs(r["nav_y"] - ey) < 0.02
                         for ex, ey in END_COORDS)
            expect = ev if is_end else ov
            if abs(float(pred.get("yaw", 99)) - expect) > 1e-6:
                errors.append((i, "yaw 与规则不一致", r["assistant"], r["rule"]))
            if abs(float(pred.get("x", 99)) - r["nav_x"]) > 1e-6 or \
               abs(float(pred.get("y", 99)) - r["nav_y"]) > 1e-6:
                errors.append((i, "坐标列与 assistant 不一致", r["assistant"]))
            kb = user[:user.find("已知物资")]
            kb_coords = [(float(m), float(n))
                          for m, n in re.findall(r"\((\d+\.\d+),\s*(\d+\.\d+)\)", kb)]
            if not any(abs(r["nav_x"] - m) < 0.02 and abs(r["nav_y"] - n) < 0.02
                       for m, n in kb_coords):
                errors.append((i, "nav_kb 不含目标坐标", r["instruction"]))
        elif r["task"] == "grasp":
            if pred.get("target") not in ("军用手电筒", "手雷", "烟雾弹"):
                errors.append((i, "grasp target 非标准名", r["assistant"]))
        elif r["task"] == "line_follow":
            if pred.get("action") not in ("start", "stop"):
                errors.append((i, "line_follow action 非法", r["assistant"]))
    if errors:
        print(f"校验失败 {len(errors)}:")
        for e in errors[:20]:
            print(" ", e)
        raise SystemExit(1)
    print(f"全量校验通过: {len(rows)} 行")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip_write", action="store_true")
    args = ap.parse_args()
    rnd = random.Random(SEED)

    wb = openpyxl.load_workbook(XLSX)
    ws = wb["Sheet1"]
    rows_raw = list(ws.iter_rows(values_only=True))
    hdr = [h for h in rows_raw[0] if h]
    rows = [dict(zip(hdr, r)) for r in rows_raw[1:]]
    print(f"Excel 载入: {len(rows)} 行")

    new_rows = build_family_rows(rows, rnd)
    rows.extend(new_rows)
    print(f"新增裸句终点样本: {len(new_rows)} 行 (现总数 {len(rows)})")
    for phrase, _ in FAMILY:
        n = sum(1 for r in rows if r["instruction"] == "指令：" + phrase)
        print(f"  {phrase}: {n} 行")

    validate(rows)

    if args.skip_write:
        print("--skip_write: 未写文件")
        return

    wb2 = openpyxl.Workbook()
    ws2 = wb2.active
    ws2.title = "Sheet1"
    ws2.append(hdr)
    for r in rows:
        ws2.append([r[h] for h in hdr])
    wb2.save(XLSX)
    print(f"Excel 已写回: {XLSX}")

    out = []
    for i, r in enumerate(rows):
        user = "\n".join([r["role_prompt"], r["nav_kb"], r["materials"], r["rule"],
                          r["instruction"], r["output_format"]])
        out.append({
            "id": f"v3_{i:04d}_r{r['role_idx']}k{r['rule_idx']}n{r['nav_idx']}m{r['mat_idx']}",
            "image": None,
            "conversations": [
                {"role": "user", "content": user},
                {"role": "assistant", "content": r["assistant"]},
            ],
        })
    with open(TRAIN_V3, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"train_v3.json 已重新生成: {len(out)} 条")


if __name__ == "__main__":
    main()
