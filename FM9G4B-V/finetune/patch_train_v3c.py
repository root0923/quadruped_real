#!/usr/bin/env python3
"""
train_v2.xlsx 第三轮补丁 (v3c):

1. 新增 8 行 "走到战术终点区域" 族终点样本:
   走到战术终点区域 / 机器狗走到战术终点区域 / 四足机器狗走到战术终点区域
   各配不同变体列组合, 规则句 3 行标准 0/1.57 + 5 行变换值
2. 规则句数值再变换: 仍是 (0, 1.57) 的 nav 行按目标点分层抽 2/3 做数值变换,
   变换后 0/1.57 行约占 nav 总量 20%
3. 全量校验后写回 Excel 并重新生成 train_v3.json

用法: python patch_train_v3c.py [--skip_write]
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

SEED = 44

FAMILY = [("走到战术终点区域", 3), ("机器狗走到战术终点区域", 3),
          ("四足机器狗走到战术终点区域", 2)]
N_FAMILY_STANDARD_RULE = 3  # 8 行中 3 行保留规则句 0/1.57

END_COORDS = [(2.86, 8.24), (2.82, 8.28)]
END_YAW_POOL = [0.5, 0.78, 1.0, 3.14]
OTHER_YAW_POOL = [1.0, 1.2, 2.0, 2.5, 3.0]

NUM_RE = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)(?![\d.])")


def parse_pred(row):
    try:
        return json.loads(row["assistant"])
    except Exception:
        return {}


def extract_rule_yaws(rule_text):
    nums = NUM_RE.findall(rule_text)
    assert len(nums) >= 2, f"规则句数字解析失败: {rule_text}"
    return float(nums[0]), float(nums[1])


def fmt(v):
    s = f"{v}"
    return s


def replace_rule_yaws(rule_text, new_end, new_other):
    nums = NUM_RE.findall(rule_text)
    result = rule_text
    result = result.replace(nums[1], fmt(new_other), 1)
    result = result.replace(nums[0], fmt(new_end), 1)
    return result


def is_end_point(row):
    if row["task"] != "nav" or row["nav_x"] is None:
        return False
    return any(abs(row["nav_x"] - ex) < 0.02 and abs(row["nav_y"] - ey) < 0.02
               for ex, ey in END_COORDS)


def build_family_rows(rows, rnd):
    """为 "走到战术终点区域" 族生成 8 行新终点样本"""
    pool = {}
    for r in rows:
        for col in ("role_prompt", "nav_kb", "materials", "rule", "output_format"):
            pool.setdefault(col, [])
            if r[col] not in pool[col]:
                pool[col].append(r[col])

    standard_rules = [r for r in pool["rule"] if extract_rule_yaws(r) == (0.0, 1.57)]
    standard_kb = [r for r in pool["nav_kb"] if "2.86" in r]   # 标准坐标变体
    jitter_kb = [r for r in pool["nav_kb"] if "2.82" in r]    # 抖动坐标变体
    assert standard_rules and standard_kb and jitter_kb, "变体池缺失"

    def idx_of(col, val, idx_col):
        for r in rows:
            if r[col] == val:
                return r[idx_col]
        return 0

    # 规则句分配: 3 行标准 + 5 行变换值
    rule_assign = [True] * N_FAMILY_STANDARD_RULE + [False] * (8 - N_FAMILY_STANDARD_RULE)
    rnd.shuffle(rule_assign)

    # nav_kb 分配: 一半标准坐标 / 一半抖动坐标
    kb_standard = [True, True, False, False, True, False, True, False]

    new_rows = []
    i = 0
    for phrase, n in FAMILY:
        for _ in range(n):
            use_standard_rule = rule_assign[i]
            use_standard_kb = kb_standard[i]
            i += 1

            role = rnd.choice(pool["role_prompt"])
            materials = rnd.choice(pool["materials"])
            output_format = rnd.choice(pool["output_format"])
            nav_kb = rnd.choice(standard_kb if use_standard_kb else jitter_kb)

            if use_standard_rule:
                rule = rnd.choice(standard_rules)
                yaw = 0.0
            else:
                base_rule = rnd.choice(standard_rules)
                new_end = rnd.choice(END_YAW_POOL)
                new_other = rnd.choice([v for v in OTHER_YAW_POOL if v != new_end])
                rule = replace_rule_yaws(base_rule, new_end, new_other)
                yaw = new_end

            ex, ey = (2.86, 8.24) if use_standard_kb else (2.82, 8.28)
            assistant = json.dumps(
                {"task": "nav", "x": ex, "y": ey, "yaw": yaw}, ensure_ascii=False)
            new_rows.append({
                "role_prompt": role, "nav_kb": nav_kb, "materials": materials,
                "rule": rule, "instruction": "指令：" + phrase,
                "output_format": output_format, "assistant": assistant,
                "nav_x": ex, "nav_y": ey, "nav_yaw": yaw, "task": "nav",
                "role_idx": idx_of("role_prompt", role, "role_idx"),
                "rule_idx": idx_of("rule", rule, "rule_idx"),
                "nav_idx": idx_of("nav_kb", nav_kb, "nav_idx"),
                "mat_idx": idx_of("materials", materials, "mat_idx"),
            })
    return new_rows


def transform_rules(rows, rnd):
    """仍是 (0, 1.57) 的 nav 行按目标点分层抽 2/3 做数值变换"""
    candidates = [i for i, r in enumerate(rows)
                  if r["task"] == "nav" and r["nav_x"] is not None
                  and extract_rule_yaws(r["rule"]) == (0.0, 1.57)]
    by_point = defaultdict(list)
    for i in candidates:
        by_point[(rows[i]["nav_x"], rows[i]["nav_y"])].append(i)

    chosen = []
    for pt, idxs in by_point.items():
        k = round(len(idxs) * 2 / 3)
        chosen.extend(rnd.sample(idxs, k))

    for i in chosen:
        r = rows[i]
        new_end = rnd.choice(END_YAW_POOL)
        new_other = rnd.choice([v for v in OTHER_YAW_POOL if v != new_end])
        r["rule"] = replace_rule_yaws(r["rule"], new_end, new_other)
        target_yaw = new_end if is_end_point(r) else new_other
        r["nav_yaw"] = target_yaw
        new_assistant = re.sub(r'"yaw":\s*[\d.]+', f'"yaw": {fmt(target_yaw)}',
                               r["assistant"], count=1)
        assert '"yaw"' in new_assistant, f"assistant yaw 替换失败: {r['assistant']}"
        r["assistant"] = new_assistant
    return len(candidates), len(chosen)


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

    # ---------- 1. 规则句数值再变换（先于新增, 避免误伤新样本） ----------
    n_std, n_chosen = transform_rules(rows, rnd)
    print(f"规则值变换: (0,1.57) nav 行 {n_std} 行, 变换 {n_chosen} 行")

    # ---------- 2. 新增 "走到战术终点区域" 族样本 ----------
    new_rows = build_family_rows(rows, rnd)
    rows.extend(new_rows)
    print(f"新增终点族样本: {len(new_rows)} 行 (现总数 {len(rows)})")
    for phrase, _ in FAMILY:
        n = sum(1 for r in rows if r["instruction"] == "指令：" + phrase)
        print(f"  {phrase}: {n} 行")

    # ---------- 3. 全量校验 ----------
    validate(rows)

    nav_rows = [r for r in rows if r["task"] == "nav" and r["nav_x"] is not None]
    n_std_now = sum(1 for r in nav_rows if extract_rule_yaws(r["rule"]) == (0.0, 1.57))
    print(f"nav 共 {len(nav_rows)} 行, 规则 (0,1.57) 剩 {n_std_now} 行 "
          f"({n_std_now / len(nav_rows):.1%})")

    yaw_dist = Counter()
    for r in nav_rows:
        ev, ov = extract_rule_yaws(r["rule"])
        yaw_dist[(ev, ov)] += 1
    print("规则句 (终点值, 其余值) 分布:")
    for k, v in sorted(yaw_dist.items(), key=lambda x: -x[1]):
        print(f"  {k}: {v} 行")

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


if __name__ == "__main__":
    main()
