#!/usr/bin/env python3
"""
train_v2.xlsx 第六轮补丁 (v3f):

探针证明模型已会读规则(0.78/0.5/3.14 全对), 唯独「终点值=0」失败——
变换值池 {0.5,0.78,1.0,3.14} 不含 0, 终点=0 的样本只剩 19 条 (0,1.57) 行。

1. 终点行 +26: 规则改为「终点=0, 其余=1.57/2.5/1.2/3.0/2.0」, yaw=0
   (终点=0 样本量 19 -> 45, 与其他变换值同量级, 且其余值多样化)
2. 其余四个点各 +10: 规则改回 (0,1.57), yaw=1.57
   (拐角 2->12, 手电筒 7->17, 手雷 6->16, 烟雾 4->14)

只改当前训练集(train_combined_v2.json 指令部分)选中的行, Excel 就地镜像;
id 与行数不变, 修改后同步重建 train_v3.json 与 train_combined_v2.json。

用法: python patch_train_v3f.py [--skip_write]
"""

import json
import re
import random
import argparse
from pathlib import Path
from collections import Counter, defaultdict

import openpyxl

BASE = Path(__file__).parent
XLSX = Path("/home/jzai/Downloads/train_v2.xlsx")
TRAIN_V3 = BASE / "train_v3.json"
COMBINED = BASE / "multi_object_dataset_jiuge" / "train_combined_v2.json"

SEED = 48

END_COORDS = [(2.86, 8.24), (2.82, 8.28)]
POINTS = {
    "拐角区": [(6.03, 1.62), (6.08, 1.58)],
    "手电筒桌": [(5.28, 3.65), (5.33, 3.60)],
    "手雷桌": [(0.03, 1.54), (0.01, 1.49)],
    "烟雾弹桌": [(0.05, 6.99), (0.09, 6.95)],
    "终点": END_COORDS,
}

# 终点行的 (新终点值, 新其余值) 指标: 15x(0,1.57) + 11x(0,其余多样)
END_ASSIGN = [(0.0, 1.57)] * 15 + [(0.0, 2.5)] * 3 + [(0.0, 1.2)] * 3 + \
             [(0.0, 3.0)] * 3 + [(0.0, 2.0)] * 2
NON_END_QUOTA = {"拐角区": 10, "手电筒桌": 10, "手雷桌": 10, "烟雾弹桌": 10}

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


def point_of(row):
    for name, coords in POINTS.items():
        if any(abs(row["nav_x"] - a) < 0.02 and abs(row["nav_y"] - b) < 0.02
               for a, b in coords):
            return name
    return None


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
        if r["task"] == "nav":
            ev, ov = extract_rule_yaws(r["rule"])
            is_end = point_of(r) == "终点"
            expect = ev if is_end else ov
            if abs(float(pred.get("yaw", 99)) - expect) > 1e-6:
                errors.append((i, "yaw 与规则不一致", r["assistant"], r["rule"]))
            if abs(float(pred.get("x", 99)) - r["nav_x"]) > 1e-6 or \
               abs(float(pred.get("y", 99)) - r["nav_y"]) > 1e-6:
                errors.append((i, "坐标列与 assistant 不一致", r["assistant"]))
            user = "\n".join([r["role_prompt"], r["nav_kb"], r["materials"], r["rule"],
                              r["instruction"], r["output_format"]])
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


def apply_edit(r, new_end, new_other, is_end):
    r["rule"] = replace_rule_yaws(r["rule"], new_end, new_other)
    yaw = new_end if is_end else new_other
    r["nav_yaw"] = yaw
    new_assistant = re.sub(r'"yaw":\s*[\d.]+', f'"yaw": {yaw}', r["assistant"], count=1)
    assert '"yaw"' in new_assistant, f"assistant yaw 替换失败: {r['assistant']}"
    r["assistant"] = new_assistant


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip_write", action="store_true")
    args = ap.parse_args()
    rnd = random.Random(SEED)

    # ---------- 载入 ----------
    wb = openpyxl.load_workbook(XLSX)
    ws = wb["Sheet1"]
    rows_raw = list(ws.iter_rows(values_only=True))
    hdr = [h for h in rows_raw[0] if h]
    rows = [dict(zip(hdr, r)) for r in rows_raw[1:]]
    print(f"Excel 载入: {len(rows)} 行")

    combined = json.load(open(COMBINED))
    ins_rows = [x for x in combined if not x.get("image")]
    det_rows = [x for x in combined if x.get("image")]
    sel_idx = []
    for x in ins_rows:
        m = re.match(r"v3_(\d{4})_", x["id"])
        assert m, f"指令样本 id 异常: {x['id']}"
        sel_idx.append(int(m.group(1)))
    print(f"当前训练集: 检测 {len(det_rows)} + 指令 {len(ins_rows)} (选中 Excel 行 {len(sel_idx)})")

    # ---------- 候选行分类 ----------
    end_cand = []
    nonend_cand = defaultdict(list)
    for i in sel_idx:
        r = rows[i]
        if r["task"] != "nav" or r["nav_x"] is None:
            continue
        ev, ov = extract_rule_yaws(r["rule"])
        pt = point_of(r)
        if pt == "终点":
            if ev != 0.0:
                end_cand.append(i)
        elif pt in NON_END_QUOTA:
            if (ev, ov) != (0.0, 1.57):
                nonend_cand[pt].append(i)
    print(f"终点候选(终点值!=0): {len(end_cand)}; 各点候选: "
          + ", ".join(f"{k}={len(v)}" for k, v in nonend_cand.items()))

    # ---------- 抽样并修改 ----------
    chosen_end = rnd.sample(end_cand, len(END_ASSIGN))
    for i, (ne, no) in zip(chosen_end, END_ASSIGN):
        apply_edit(rows[i], ne, no, True)

    for pt, quota in NON_END_QUOTA.items():
        chosen = rnd.sample(nonend_cand[pt], quota)
        for i in chosen:
            apply_edit(rows[i], 0.0, 1.57, False)
    print(f"修改: 终点 {len(chosen_end)} 行 (终点=0), 其余 4 点 {sum(NON_END_QUOTA.values())} 行 (0,1.57)")

    # ---------- 校验与统计 ----------
    validate(rows)

    def stat_dist():
        c = defaultdict(lambda: [0, 0])
        for i in sel_idx:
            r = rows[i]
            if r["task"] != "nav" or r["nav_x"] is None:
                continue
            ev, ov = extract_rule_yaws(r["rule"])
            pt = point_of(r)
            c[pt][1] += 1
            if (ev, ov) == (0.0, 1.57):
                c[pt][0] += 1
            if pt == "终点" and ev == 0.0:
                pass
        return c

    c = stat_dist()
    end_zero = sum(1 for i in sel_idx if rows[i]["task"] == "nav" and rows[i]["nav_x"] is not None
                  and point_of(rows[i]) == "终点" and extract_rule_yaws(rows[i]["rule"])[0] == 0.0)
    n_std = sum(v[0] for v in c.values())
    n_nav = sum(v[1] for v in c.values())
    print("修改后训练集分布:")
    for k in ("终点", "拐角区", "手电筒桌", "手雷桌", "烟雾弹桌"):
        print(f"  {k}: std {c[k][0]}/{c[k][1]}")
    print(f"  合计 std: {n_std}/{n_nav} ({n_std/n_nav:.1%}); 终点=0 样本: {end_zero}")

    if args.skip_write:
        print("--skip_write: 未写文件")
        return

    # ---------- 写回 Excel + train_v3 ----------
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

    # ---------- 同步更新 combined ----------
    v3_by_id = {x["id"]: x for x in out}
    updated_ins = [v3_by_id[x["id"]] for x in ins_rows]
    final = det_rows + updated_ins
    with open(COMBINED, "w", encoding="utf-8") as f:
        json.dump(final, f, ensure_ascii=False, indent=1)
    print(f"train_combined_v2.json 已更新: {len(final)} 条 (检测 {len(det_rows)} : 指令 {len(updated_ins)})")


if __name__ == "__main__":
    main()
