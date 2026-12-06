#!/usr/bin/env python3
"""
检测数据增广 + 重建 train_combined

1. 对 train_combined.json 中 438 条检测样本各生成 1 条增广:
   水平翻转(bbox 镜像: x1'=1000-x2, x2'=1000-x1) / 亮度 / 对比度 及其组合,
   增广图保存为原图同目录 <name>_aug.jpg
2. 从 train_v3.json 抽 876 条指令样本(优先保留 yaw 变体行和全部终点行),
   与 876 条检测样本合并为 train_combined_v2.json (约 1:1)

用法: python build_detection_aug.py
"""

import json
import re
import random
from pathlib import Path
from collections import Counter, defaultdict

from PIL import Image, ImageEnhance

import openpyxl  # noqa: F401  (build_train_v3 依赖)

import build_train_v3 as B

BASE = Path(__file__).parent
COMBINED = BASE / "multi_object_dataset_jiuge" / "train_combined.json"
TRAIN_V3 = BASE / "train_v3.json"
OUT = BASE / "multi_object_dataset_jiuge" / "train_combined_v2.json"

SEED = 42
N_INSTRUCTION = 876
AUG_TYPES = [("flip", 0.40), ("flip_bright", 0.15), ("flip_contrast", 0.15),
             ("bright", 0.15), ("contrast", 0.15)]
BRIGHT_RANGE = (0.75, 1.25)
CONTRAST_RANGE = (0.75, 1.25)

BOX_RE = re.compile(r"<box>(\d+)\s+(\d+)\s+(\d+)\s+(\d+)</box>")
RULE_NUM_RE = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)(?![\d.])")

# 优先入选的措辞模式(v3b 补丁新增的物资桌模式族 + 官方句)
PRIORITY_PATTERNS = ["所在的物资存储点", "存放处", "所在位置", "所在区域", "点位"]
OFFICIAL_SENTENCES = [
    "四足机器狗巡线出发到战术拐角区", "导航穿越战术拐角区",
    "到达军用手电筒所在的物资存储点", "抓取军用手电筒", "到达战术终点",
]


def flip_bbox(content: str) -> str:
    def repl(m):
        x1, y1, x2, y2 = map(int, m.groups())
        return f"<box>{1000 - x2} {y1} {1000 - x1} {y2}</box>"
    return BOX_RE.sub(repl, content)


def jitter(img: Image.Image, factor_range, rnd):
    return ImageEnhance.Brightness(img).enhance(rnd.uniform(*factor_range))


def contrast(img: Image.Image, factor_range, rnd):
    return ImageEnhance.Contrast(img).enhance(rnd.uniform(*factor_range))


def build_detection_aug(det_samples, rnd):
    """每条检测样本生成 1 条增广样本(含新图片文件), 返回 (样本, 翻转条数)"""
    aug = []
    n_flip = 0
    for s in det_samples:
        img_path = BASE / s["image"].lstrip("./")
        assert img_path.exists(), f"图片不存在: {img_path}"
        img = Image.open(img_path).convert("RGB")

        r = rnd.random()
        acc = 0.0
        aug_type = "flip"
        for name, w in AUG_TYPES:
            acc += w
            if r <= acc:
                aug_type = name
                break

        if "flip" in aug_type:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        if "bright" in aug_type:
            img = jitter(img, BRIGHT_RANGE, rnd)
        if "contrast" in aug_type:
            img = contrast(img, CONTRAST_RANGE, rnd)

        out_path = img_path.with_name(img_path.stem + "_aug.jpg")
        if not out_path.exists():
            img.save(out_path, quality=92)

        new_assistant = s["conversations"][-1]["content"]
        if "flip" in aug_type:
            new_assistant = flip_bbox(new_assistant)
            n_flip += 1
        aug.append({
            "id": f"{s['id']}_aug",
            "image": "./" + str(out_path.relative_to(BASE)),
            "conversations": [
                {"role": "user", "content": s["conversations"][0]["content"]},
                {"role": "assistant", "content": new_assistant},
            ],
        })
    return aug, n_flip


def select_instruction(rnd):
    """从 train_v3.json 优先抽 yaw 变体行与终点行, 其余分层补齐"""
    v3 = json.load(open(TRAIN_V3))
    for x in v3:
        user = x["conversations"][0]["content"]
        ins = user.split("指令：")[1].split("\n")[0]
        m = re.search(r"规则：.*", user)
        rule = m.group(0) if m else ""
        nums = RULE_NUM_RE.findall(rule)
        x["_yaw_variant"] = len(nums) >= 2 and (float(nums[0]), float(nums[1])) != (0.0, 1.57)
        ma = x["conversations"][-1]["content"]
        try:
            pred = json.loads(ma)
        except Exception:
            pred = {}
        x["_is_end"] = pred.get("task") == "nav" and abs(pred.get("x", 99) - 2.86) < 0.05 \
            and abs(pred.get("y", 99) - 8.24) < 0.05
        x["_pattern"] = (pred.get("task") == "nav" and any(p in ins for p in PRIORITY_PATTERNS)) \
            or ins in OFFICIAL_SENTENCES
        x["_task"] = pred.get("task")

    priority = [x for x in v3 if x["_yaw_variant"] or x["_is_end"] or x["_pattern"]]
    rest = [x for x in v3 if not (x["_yaw_variant"] or x["_is_end"] or x["_pattern"])]
    print(f"指令优先池: {len(priority)} (yaw变体 {sum(1 for x in v3 if x['_yaw_variant'])}, "
          f"终点 {sum(1 for x in v3 if x['_is_end'])}, 模式族/官方句 {sum(1 for x in v3 if x['_pattern'])})")

    selected = list(priority[:N_INSTRUCTION])
    need = N_INSTRUCTION - len(selected)
    if need > 0:
        by_task = defaultdict(list)
        for x in rest:
            by_task[x["_task"]].append(x)
        total_rest = len(rest)
        fills = []
        for task, pool in sorted(by_task.items()):
            k = round(len(pool) / total_rest * need)
            k = min(k, len(pool))
            fills.extend(rnd.sample(pool, k))
        selected.extend(fills[:need])

    for x in selected:
        x.pop("_yaw_variant"), x.pop("_is_end"), x.pop("_pattern"), x.pop("_task")
    assert len(selected) == N_INSTRUCTION, f"指令抽样 {len(selected)} != {N_INSTRUCTION}"
    return selected


def main():
    rnd = random.Random(SEED)
    combined = json.load(open(COMBINED))
    det = [x for x in combined if x.get("image")]
    old_ins = [x for x in combined if not x.get("image")]
    print(f"原 train_combined: 检测 {len(det)} + 指令 {len(old_ins)}")

    aug, n_flip = build_detection_aug(det, rnd)
    print(f"检测增广: +{len(aug)} 条 (含翻转 {n_flip} 条)")

    ins = select_instruction(rnd)
    print(f"指令抽样: {len(ins)} 条")

    final = det + aug + ins
    rnd.shuffle(final)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(final, f, ensure_ascii=False, indent=1)
    print(f"train_combined_v2.json: {len(final)} 条 "
          f"(检测 {len(det)+len(aug)} : 指令 {len(ins)}) -> {OUT}")


if __name__ == "__main__":
    main()
