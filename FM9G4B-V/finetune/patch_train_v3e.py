#!/usr/bin/env python3
"""
train_v2.xlsx 第五轮补丁 (v3e):

1. 规则 (0, 1.57) 比例 20.6% -> ~10%: 从剩余 171 行标准规则 nav 行按目标点分层再变换
2. 官方 5 句补齐到每句 4 行 (抓取军用手电筒已有 2 行, 其余各 1 行):
   四足机器狗巡线出发到战术拐角区 +3 / 导航穿越战术拐角区 +3 /
   到达军用手电筒所在的物资存储点 +3 / 抓取军用手电筒 +2 / 到达战术终点 +3
   nav 行规则句用变换值, 官方句原文不动
3. 全量校验后写回 Excel 并重新生成 train_v3.json

用法: python patch_train_v3e.py [--skip_write]
"""

import json
import re
import random
import argparse
from pathlib import Path
from collections import defaultdict

import openpyxl

BASE = Path(__file__).parent
XLSX = Path("/home/jzai/Downloads/train_v2.xlsx")
TRAIN_V3 = BASE / "train_v3.json"

SEED = 46
STD_RATIO_TARGET = 0.10

END_COORDS = [(2.86, 8.24), (2.82, 8.28)]
END_YAW_POOL = [0.5, 0.78, 1.0, 3.14]
OTHER_YAW_POOL = [1.0, 1.2, 2.0, 2.5, 3.0]

NUM_RE = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)(?![\d.])")

# 官方句: (措辞, 任务类型, 新增行数)
OFFICIAL = [
    ("四足机器狗巡线出发到战术拐角区", "line_follow", 3),
    ("导航穿越战术拐角区", "nav_corridor", 3),
    ("到达军用手电筒所在的物资存储点", "nav_flashlight", 3),
    ("抓取军用手电筒", "grasp", 2),
    ("到达战术终点", "nav_end", 3),
]

# nav 类型: (标准坐标, 标准kb标记, 抖动坐标, 抖动kb标记)
NAV_POINTS = {
    "nav_corridor": ((6.03, 1.62), "6.03", (6.08, 1.58), "6.08"),
    "nav_flashlight": ((5.28, 3.65), "5.28", (5.33, 3.60), "5.33"),
    "nav_end": ((2.86, 8.24), "2.86", (2.82, 8.28), "2.82"),
}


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


def is_end_point(row):
    if row["task"] != "nav" or row["nav_x"] is None:
        return False
    return any(abs(row["nav_x"] - ex) < 0.02 and abs(row["nav_y"] - ey) < 0.02
               for ex, ey in END_COORDS)


def transform_rules(rows, rnd):
    """把 (0,1.57) nav 行降到 nav 总量的 ~10%"""
    nav_all = [i for i, r in enumerate(rows)
               if r["task"] == "nav" and r["nav_x"] is not None]
    candidates = [i for i in nav_all if extract_rule_yaws(rows[i]["rule"]) == (0.0, 1.57)]
    target_std = round(STD_RATIO_TARGET * len(nav_all))
    n_transform = len(candidates) - target_std
    print(f"nav 共 {len(nav_all)} 行, 标准 {len(candidates)} 行, "
          f"目标保留 {target_std} 行, 再变换 {n_transform} 行")

    by_point = defaultdict(list)
    for i in candidates:
        by_point[(rows[i]["nav_x"], rows[i]["nav_y"])].append(i)

    # 按目标点比例分配变换名额
    chosen = []
    total_cand = len(candidates)
    allocated = 0
    pts = list(by_point.items())
    for pt, idxs in pts:
        k = round(len(idxs) / total_cand * n_transform)
        k = min(k, len(idxs))
        chosen.extend(rnd.sample(idxs, k))
        allocated += k
    # 修正四舍五入误差
    rest = [i for pt, idxs in pts for i in idxs if i not in set(chosen)]
    if allocated < n_transform and rest:
        chosen.extend(rnd.sample(rest, min(n_transform - allocated, len(rest))))
    chosen = set(chosen)

    for i in chosen:
        r = rows[i]
        new_end = rnd.choice(END_YAW_POOL)
        new_other = rnd.choice([v for v in OTHER_YAW_POOL if v != new_end])
        r["rule"] = replace_rule_yaws(r["rule"], new_end, new_other)
        target_yaw = new_end if is_end_point(r) else new_other
        r["nav_yaw"] = target_yaw
        new_assistant = re.sub(r'"yaw":\s*[\d.]+', f'"yaw": {target_yaw}',
                               r["assistant"], count=1)
        assert '"yaw"' in new_assistant, f"assistant yaw 替换失败: {r['assistant']}"
        r["assistant"] = new_assistant
    return len(chosen)


def build_official_rows(rows, rnd):
    pool = {}
    for r in rows:
        for col in ("role_prompt", "nav_kb", "materials", "rule", "output_format"):
            pool.setdefault(col, [])
            if r[col] not in pool[col]:
                pool[col].append(r[col])

    standard_rules = [r for r in pool["rule"] if extract_rule_yaws(r) == (0.0, 1.57)]
    assert standard_rules, "标准规则句池缺失"

    def idx_of(col, val, idx_col):
        for r in rows:
            if r[col] == val:
                return r[idx_col]
        return 0

    def varied_rule():
        base = rnd.choice(standard_rules)
        new_end = rnd.choice(END_YAW_POOL)
        new_other = rnd.choice([v for v in OTHER_YAW_POOL if v != new_end])
        return replace_rule_yaws(base, new_end, new_other), new_end, new_other

    new_rows = []
    for phrase, nav_type, n in OFFICIAL:
        for j in range(n):
            role = rnd.choice(pool["role_prompt"])
            materials = rnd.choice(pool["materials"])
            output_format = rnd.choice(pool["output_format"])
            rule = rnd.choice(pool["rule"])
            nav_x = nav_y = nav_yaw = None
            task = "grasp" if nav_type == "grasp" else \
                "line_follow" if nav_type == "line_follow" else "nav"

            if task == "nav":
                std_coord, std_mark, jit_coord, jit_mark = NAV_POINTS[nav_type]
                use_std = (j % 2 == 0)
                coord = std_coord if use_std else jit_coord
                mark = std_mark if use_std else jit_mark
                nav_kb = rnd.choice([r for r in pool["nav_kb"] if mark in r])
                rule, new_end, new_other = varied_rule()
                yaw = new_end if nav_type == "nav_end" else new_other
                nav_x, nav_y, nav_yaw = coord[0], coord[1], yaw
                assistant = json.dumps({"task": "nav", "x": coord[0], "y": coord[1],
                                        "yaw": yaw}, ensure_ascii=False)
            elif task == "grasp":
                nav_kb = rnd.choice(pool["nav_kb"])
                assistant = '{"task": "grasp", "target": "军用手电筒"}'
            else:
                nav_kb = rnd.choice(pool["nav_kb"])
                assistant = '{"task": "line_follow", "action": "start"}'

            new_rows.append({
                "role_prompt": role, "nav_kb": nav_kb, "materials": materials,
                "rule": rule, "instruction": "指令：" + phrase,
                "output_format": output_format, "assistant": assistant,
                "nav_x": nav_x, "nav_y": nav_y, "nav_yaw": nav_yaw, "task": task,
                "role_idx": idx_of("role_prompt", role, "role_idx"),
                "rule_idx": idx_of("rule", rule, "rule_idx"),
                "nav_idx": idx_of("nav_kb", nav_kb, "nav_idx"),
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
            expect = ev if is_end_point(r) else ov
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

    # ---------- 1. 规则值再变换到 ~10% ----------
    n_transformed = transform_rules(rows, rnd)
    print(f"实际再变换 {n_transformed} 行")

    # ---------- 2. 官方句补齐 ----------
    new_rows = build_official_rows(rows, rnd)
    rows.extend(new_rows)
    print(f"官方句新增: {len(new_rows)} 行 (现总数 {len(rows)})")
    for phrase, _, _ in OFFICIAL:
        n = sum(1 for r in rows if r["instruction"] == "指令：" + phrase)
        print(f"  {phrase}: {n} 行")

    # ---------- 3. 校验与统计 ----------
    validate(rows)
    nav_rows = [r for r in rows if r["task"] == "nav" and r["nav_x"] is not None]
    n_std = sum(1 for r in nav_rows if extract_rule_yaws(r["rule"]) == (0.0, 1.57))
    print(f"nav 共 {len(nav_rows)} 行, 规则 (0,1.57) 剩 {n_std} 行 ({n_std/len(nav_rows):.1%})")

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
