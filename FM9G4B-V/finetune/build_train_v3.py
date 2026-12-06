#!/usr/bin/env python3
"""
train_v2.xlsx / train_v2.json 数据维护脚本（v3 迭代）

步骤:
  1. 同步删除: Excel 中与 train_v2.json 不匹配的行(用户已在 json 里删掉的)
  2. 终点措辞覆盖: 将重复措辞的终点行原地改写为新措辞(不增行, 保持比例)
  3. yaw 数值变换: 约 40% nav 行, 规则句中终点值 0 -> {0.5,0.78,1.0,3.14},
     其余值 1.57 -> {1.0,1.2,2.0,2.5,3.0}, 同步改 nav_yaw / assistant
  4. 全量校验: 从每行 prompt 反解规则数值, 与 assistant 断言一致
  5. 写回 Excel(原文件, 已有备份) + 生成 train_v3.json

用法: python build_train_v3.py [--skip_write]   # --skip_write 只跑校验不写文件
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
TRAIN_V2 = BASE / "train_v2.json"
TRAIN_V3 = BASE / "train_v3.json"

SEED = 42
END_COORDS = [(2.86, 8.24), (2.82, 8.28)]
END_YAW_POOL = [0.5, 0.78, 1.0, 3.14]
OTHER_YAW_POOL = [1.0, 1.2, 2.0, 2.5, 3.0]
NAV_TRANSFORM_RATIO = 0.4

# ============ 终点新措辞池: 基础句 x 三种主语 ============
END_BASE_PHRASES = [
    "前往战术终点", "前往终点", "前往终点线", "前往终点区域", "前往最终目的地",
    "前往战术终点位置", "移动到终点位置", "移动到战术终点", "移动到终点区域",
    "移动到最终目的地", "冲向终点", "冲向战术终点", "冲向最终目的地", "冲向终点线",
    "奔赴终点", "奔赴战术终点", "奔赴最终目的地", "奔赴终点区域",
    "驶向终点", "驶向战术终点", "开赴最终目的地", "开赴终点区域", "开赴战术终点",
    "机动到终点", "机动到战术终点", "向终点进发", "朝终点机动", "进发到战术终点",
    "赶赴终点", "赶赴战术终点", "冲刺到终点线", "奔向终点位置", "奔向战术终点区域",
    "走到战术终点区域", "走到终点位置", "走到终点区域", "走到最终目的地",
    "去往终点", "出发前往战术终点", "出发去终点", "出发，去终点",
    "开到终点", "开到战术终点", "移动至终点", "前进到战术终点", "进击到终点",
    "行进至终点", "行军至战术终点",
]
SUBJECTS = ["", "机器狗", "四足机器狗"]


def build_new_end_phrases(n, existing):
    """生成 n 条不与 existing 冲突的新终点指令"""
    out = []
    for subj in SUBJECTS:
        for base in END_BASE_PHRASES:
            s = subj + base
            if s and s not in existing and s not in out:
                out.append(s)
    return out[:n]


def is_end_point(row):
    if row["task"] != "nav" or row["nav_x"] is None:
        return False
    return any(abs(row["nav_x"] - ex) < 0.02 and abs(row["nav_y"] - ey) < 0.02
               for ex, ey in END_COORDS)


NUM_RE = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)(?![\d.])")


def extract_rule_yaws(rule_text):
    """规则句中所有独立数字, 前两个依次为 终点值 / 其余值"""
    nums = NUM_RE.findall(rule_text)
    assert len(nums) >= 2, f"规则句数字解析失败: {rule_text}"
    return float(nums[0]), float(nums[1])


def fmt(v):
    return str(v)


def replace_rule_yaws(rule_text, new_end, new_other):
    nums = NUM_RE.findall(rule_text)
    result = rule_text
    # 从后往前替换, 每个值只换第一次出现
    result = result.replace(nums[1], fmt(new_other), 1)
    result = result.replace(nums[0], fmt(new_end), 1)
    return result


def parse_json_safe(s):
    try:
        return json.loads(s)
    except Exception:
        return None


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
    data = [dict(zip(hdr, r)) for r in rows_raw[1:]]
    print(f"Excel 载入: {len(data)} 行")

    dj = json.load(open(TRAIN_V2))
    jkeys = Counter()
    for x in dj:
        u = x["conversations"][0]["content"]
        ins = u.split("指令：")[1].split("\n")[0]
        jkeys[(ins, x["conversations"][-1]["content"])] += 1
    print(f"train_v2.json: {len(dj)} 条")

    # ---------- 1. 同步删除 ----------
    kept = []
    pending = defaultdict(list)  # key -> 待匹配行下标
    for i, r in enumerate(data):
        pending[(r["instruction"].replace("指令：", ""), r["assistant"])].append(i)
    deleted = []
    for i, r in enumerate(data):
        key = (r["instruction"].replace("指令：", ""), r["assistant"])
        if jkeys.get(key, 0) > 0:
            jkeys[key] -= 1
            kept.append(r)
        else:
            deleted.append(r)
    print(f"同步删除: 删 {len(deleted)} 行, 保留 {len(kept)} 行")
    assert len(kept) == len(dj), "删除后行数与 json 不一致!"

    # ---------- 2. 终点措辞改写 ----------
    all_ins = set(r["instruction"].replace("指令：", "") for r in kept)
    end_rows = [(i, r) for i, r in enumerate(kept) if is_end_point(r)]
    groups = defaultdict(list)
    for i, r in end_rows:
        groups[r["instruction"].replace("指令：", "")].append(i)
    surplus = []
    for ins, idxs in groups.items():
        surplus.extend(idxs[1:])  # 每种措辞保留 1 行, 其余待改写
    surplus.sort()
    print(f"终点行 {len(end_rows)} 行, 措辞 {len(groups)} 种, 重复冗余 {len(surplus)} 行")

    new_phrases = build_new_end_phrases(len(surplus), all_ins)
    assert len(new_phrases) >= len(surplus), \
        f"新措辞池不足: 需要 {len(surplus)}, 仅有 {len(new_phrases)}"
    assert len(set(new_phrases)) == len(new_phrases), "新措辞池内部有重复"
    for idx, phrase in zip(surplus, new_phrases):
        kept[idx]["instruction"] = "指令：" + phrase
    print(f"终点措辞改写: {len(surplus)} 行 -> {len(set(new_phrases))} 种新措辞")

    # ---------- 3. yaw 数值变换 ----------
    nav_idx_all = [i for i, r in enumerate(kept) if r["task"] == "nav" and r["nav_x"] is not None]
    # 分层: 每个目标点(按 nav_x/nav_y)抽 40%
    by_point = defaultdict(list)
    for i in nav_idx_all:
        by_point[(kept[i]["nav_x"], kept[i]["nav_y"])].append(i)
    chosen = []
    for pt, idxs in by_point.items():
        k = int(len(idxs) * NAV_TRANSFORM_RATIO)
        chosen.extend(rnd.sample(idxs, k))
    print(f"yaw 变换: nav 共 {len(nav_idx_all)} 行, 分层抽样 {len(chosen)} 行")

    for i in chosen:
        r = kept[i]
        old_end, old_other = extract_rule_yaws(r["rule"])
        new_end = rnd.choice(END_YAW_POOL)
        new_other = rnd.choice([v for v in OTHER_YAW_POOL if v != new_end])
        r["rule"] = replace_rule_yaws(r["rule"], new_end, new_other)
        target_yaw = new_end if is_end_point(r) else new_other
        r["nav_yaw"] = target_yaw
        new_assistant = re.sub(r'"yaw":\s*[\d.]+', f'"yaw": {fmt(target_yaw)}', r["assistant"], count=1)
        assert new_assistant != r["assistant"] or f"{target_yaw}" == re.search(r'"yaw":\s*([\d.]+)', r["assistant"]).group(1), \
            f"assistant yaw 替换失败: {r['assistant']}"
        r["assistant"] = new_assistant

    # ---------- 4. 全量校验 ----------
    errors = []
    for i, r in enumerate(kept):
        user = "\n".join([r["role_prompt"], r["nav_kb"], r["materials"], r["rule"],
                         r["instruction"], r["output_format"]])
        pred = parse_json_safe(r["assistant"])
        if pred is None:
            errors.append((i, "assistant 非合法 JSON", r["assistant"]))
            continue
        if "指令：" not in r["instruction"]:
            errors.append((i, "instruction 缺少前缀", r["instruction"]))
        if r["task"] == "nav":
            ev, ov = extract_rule_yaws(r["rule"])
            expect_yaw = ev if is_end_point(r) else ov
            got_yaw = pred.get("yaw")
            if abs(float(got_yaw) - expect_yaw) > 1e-6:
                errors.append((i, f"yaw 不一致: 期望 {expect_yaw}, assistant {got_yaw}", r["rule"]))
            if abs(float(pred.get("x", 99)) - r["nav_x"]) > 1e-6 or abs(float(pred.get("y", 99)) - r["nav_y"]) > 1e-6:
                errors.append((i, "坐标列与 assistant 不一致", r["assistant"]))
            kb = user[:user.find("已知物资")]
            kb_coords = [(float(m), float(n)) for m, n in re.findall(r"\((\d+\.\d+),\s*(\d+\.\d+)\)", kb)]
            if not any(abs(r["nav_x"] - m) < 0.02 and abs(r["nav_y"] - n) < 0.02 for m, n in kb_coords):
                errors.append((i, "nav_kb 中不含目标点坐标", r["instruction"]))
        elif r["task"] == "grasp":
            if pred.get("target") not in ("军用手电筒", "手雷", "烟雾弹"):
                errors.append((i, "grasp target 非标准名", r["assistant"]))
        elif r["task"] == "line_follow":
            if pred.get("action") not in ("start", "stop"):
                errors.append((i, "line_follow action 非法", r["assistant"]))
    if errors:
        print(f"\n校验失败 {len(errors)} 行:")
        for e in errors[:20]:
            print(" ", e)
        raise SystemExit(1)
    print(f"全量校验通过: {len(kept)} 行")

    # 统计
    yaw_dist = Counter()
    for r in kept:
        if r["task"] == "nav":
            ev, ov = extract_rule_yaws(r["rule"])
            yaw_dist[(ev, ov)] += 1
    print("规则句 (终点值, 其余值) 分布:")
    for k, v in sorted(yaw_dist.items()):
        print(f"  {k}: {v} 行")

    end_ins_new = Counter()
    for r in kept:
        if is_end_point(r):
            end_ins_new[r["instruction"]] += 1
    print(f"终点行现措辞数: {len(end_ins_new)} (重复冗余 {sum(v-1 for v in end_ins_new.values() if v>1)} 行)")

    if args.skip_write:
        print("--skip_write: 未写文件")
        return

    # ---------- 5a. 写回 Excel ----------
    wb2 = openpyxl.Workbook()
    ws2 = wb2.active
    ws2.title = "Sheet1"
    ws2.append(hdr)
    for r in kept:
        ws2.append([r[h] for h in hdr])
    wb2.save(XLSX)
    print(f"Excel 已写回: {XLSX}")

    # ---------- 5b. 生成 train_v3.json ----------
    out = []
    for i, r in enumerate(kept):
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
    print(f"train_v3.json 已生成: {len(out)} 条 -> {TRAIN_V3}")


if __name__ == "__main__":
    main()
