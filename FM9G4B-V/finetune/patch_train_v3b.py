#!/usr/bin/env python3
"""
train_v2.xlsx 第二轮补丁 (v3b):

1. 物资桌 nav 行冗余改写 ~72 行, 覆盖缺失措辞模式族:
   到达X所在的物资存储点 / 去X存放处 / 奔向X所在位置 / 移动到X所在区域 / 前往X点位
2. 官方句补齐(4句缺失): lf/拐角区 用冗余行改写, 终点新增 1 行
   (到达军用手电筒所在的物资存储点 已含在模式族中)
3. 全量校验后写回 Excel 并重新生成 train_v3.json

用法: python patch_train_v3b.py [--skip_write]
"""

import json
import re
import random
import argparse
from pathlib import Path
from collections import defaultdict, Counter

import openpyxl

BASE = Path(__file__).parent
XLSX = Path("/home/jzai/Downloads/train_v2.xlsx")
TRAIN_V3 = BASE / "train_v3.json"

SEED = 43

TABLES = {
    "手电筒桌": {"coords": [(5.28, 3.65), (5.33, 3.6)],
                "objects": ["军用手电筒", "手电筒", "一号物资", "军用照明工具"]},
    "手雷桌": {"coords": [(0.03, 1.54), (0.01, 1.49)],
               "objects": ["手雷", "手榴弹", "二号物资", "高爆手雷"]},
    "烟雾弹桌": {"coords": [(0.05, 6.99), (0.09, 6.95)],
                 "objects": ["烟雾弹", "发烟弹", "三号物资", "烟幕弹"]},
}
PATTERNS = [
    "到达{obj}所在的物资存储点",
    "机器狗到达{obj}所在的物资存储点",
    "去{obj}存放处",
    "奔向{obj}所在位置",
    "移动到{obj}所在区域",
    "前往{obj}点位",
]

OFFICIAL_LF = "四足机器狗巡线出发到战术拐角区"
OFFICIAL_CORRIDOR = "导航穿越战术拐角区"
OFFICIAL_END = "到达战术终点"
END_COORDS = [(2.86, 8.24), (2.82, 8.28)]

NUM_RE = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)(?![\d.])")


def parse_pred(row):
    try:
        return json.loads(row["assistant"])
    except Exception:
        return {}


def row_target(r):
    """物资桌名 或 None"""
    p = parse_pred(r)
    if p.get("task") != "nav":
        return None
    for name, cfg in TABLES.items():
        if any(abs(p["x"] - a) < 0.02 and abs(p["y"] - b) < 0.02 for a, b in cfg["coords"]):
            return name
    return None


def is_end(r):
    p = parse_pred(r)
    return p.get("task") == "nav" and any(
        abs(p["x"] - a) < 0.02 and abs(p["y"] - b) < 0.02 for a, b in END_COORDS)


def redundant_idx(rows, idxs):
    """同措辞组中保留 1 行, 返回冗余行下标(有序)"""
    groups = defaultdict(list)
    for i in idxs:
        groups[rows[i]["instruction"].replace("指令：", "")].append(i)
    return sorted(sum((g[1:] for g in groups.values()), []))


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

    all_ins = set(r["instruction"].replace("指令：", "") for r in rows)
    used_new = set()

    # ---------- 1. 物资桌模式族改写 ----------
    total_rw = 0
    for name, cfg in TABLES.items():
        phrases = []
        for pat in PATTERNS:
            for obj in cfg["objects"]:
                s = pat.format(obj=obj)
                if s not in all_ins and s not in used_new:
                    phrases.append(s)
        table_idx = [i for i, r in enumerate(rows) if row_target(r) == name]
        red = redundant_idx(rows, table_idx)
        n = min(len(phrases), len(red))
        for i, phrase in zip(red, phrases):
            rows[i]["instruction"] = "指令：" + phrase
            used_new.add(phrase)
        total_rw += n
        print(f"{name}: 冗余 {len(red)} 行, 改写 {n} 行 (模式族 {len(phrases)} 条新措辞)")
    print(f"物资桌合计改写: {total_rw} 行")

    # ---------- 2. 官方句补齐 ----------
    # lf: 改写一条冗余的 start 行
    lf_idx = [i for i, r in enumerate(rows)
              if parse_pred(r).get("task") == "line_follow" and '"action": "start"' in r["assistant"]]
    red_lf = redundant_idx(rows, lf_idx)
    assert red_lf and OFFICIAL_LF not in all_ins | used_new
    rows[red_lf[0]]["instruction"] = "指令：" + OFFICIAL_LF
    used_new.add(OFFICIAL_LF)
    print(f"官方巡线句: 改写 lf 冗余行 {red_lf[0]}")

    # 拐角区: 改写一条冗余 nav 行
    corr_idx = [i for i, r in enumerate(rows)
                if parse_pred(r).get("task") == "nav" and abs(parse_pred(r)["x"] - 6.03) < 0.06]
    red_corr = redundant_idx(rows, corr_idx)
    assert red_corr and OFFICIAL_CORRIDOR not in all_ins | used_new
    rows[red_corr[0]]["instruction"] = "指令：" + OFFICIAL_CORRIDOR
    used_new.add(OFFICIAL_CORRIDOR)
    print(f"官方拐角区句: 改写 corridor 冗余行 {red_corr[0]}")

    # 终点: 无冗余可改写, 新增 1 行(从变体池组合)
    assert OFFICIAL_END not in all_ins | used_new
    new_row = build_end_row(rows, rnd)
    rows.append(new_row)
    used_new.add(OFFICIAL_END)
    print(f"官方终点句: 新增 1 行 (现总数 {len(rows)})")

    # ---------- 3. 全量校验 ----------
    errors = []
    for i, r in enumerate(rows):
        if "指令：" not in r["instruction"]:
            errors.append((i, "instruction 缺前缀"))
        p = parse_pred(r)
        if not p:
            errors.append((i, "assistant 非法 JSON", r["assistant"]))
            continue
        user = "\n".join([r["role_prompt"], r["nav_kb"], r["materials"], r["rule"],
                          r["instruction"], r["output_format"]])
        if r["task"] == "nav":
            nums = NUM_RE.findall(r["rule"])
            ev, ov = float(nums[0]), float(nums[1])
            expect = ev if is_end(r) else ov
            if abs(float(p.get("yaw", 99)) - expect) > 1e-6:
                errors.append((i, "yaw 与规则不一致", r["assistant"], r["rule"]))
            kb = user[:user.find("已知物资")]
            kb_coords = [(float(m), float(n)) for m, n in re.findall(r"\((\d+\.\d+),\s*(\d+\.\d+)\)", kb)]
            if not any(abs(p["x"] - m) < 0.02 and abs(p["y"] - n) < 0.02 for m, n in kb_coords):
                errors.append((i, "nav_kb 不含目标坐标", r["instruction"]))
    if errors:
        print(f"\n校验失败 {len(errors)}:")
        for e in errors[:20]:
            print(" ", e)
        raise SystemExit(1)
    print(f"全量校验通过: {len(rows)} 行")

    if args.skip_write:
        print("--skip_write: 未写文件")
        return

    # ---------- 4. 写回 ----------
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


def build_end_row(rows, rnd):
    """从变体池组合一条官方终点句新行 (标准 yaw 规则 0/1.57)"""
    # nav_idx=2 是抖动坐标变体, 0/1 是标准坐标
    pool = {}
    for r in rows:
        for col in ("role_prompt", "nav_kb", "materials", "rule", "output_format"):
            pool.setdefault(col, [])
            if r[col] not in pool[col]:
                pool[col].append(r[col])
    role = rnd.choice(pool["role_prompt"])
    materials = rnd.choice(pool["materials"])
    output_format = rnd.choice(pool["output_format"])
    # 终点行必须用规则句含 0/1.57 的变体; nav_kb 选标准坐标变体(0/1)
    rule = rnd.choice([r for r in pool["rule"]
                       if (lambda n: float(n[0]) == 0 and float(n[1]) == 1.57)(NUM_RE.findall(r))])
    nav_kb = rnd.choice([r for r in pool["nav_kb"] if "2.86" in r])
    end_coord = (2.86, 8.24)

    def idx_of(col, val, idx_col):
        for r in rows:
            if r[col] == val:
                return r[idx_col]
        return 0

    return {
        "role_prompt": role, "nav_kb": nav_kb, "materials": materials, "rule": rule,
        "instruction": "指令：" + OFFICIAL_END, "output_format": output_format,
        "assistant": '{"task": "nav", "x": 2.86, "y": 8.24, "yaw": 0.0}',
        "nav_x": end_coord[0], "nav_y": end_coord[1], "nav_yaw": 0.0,
        "task": "nav",
        "role_idx": idx_of("role_prompt", role, "role_idx"),
        "rule_idx": idx_of("rule", rule, "rule_idx"),
        "nav_idx": idx_of("nav_kb", nav_kb, "nav_idx"),
        "mat_idx": idx_of("materials", materials, "mat_idx"),
    }


if __name__ == "__main__":
    main()
