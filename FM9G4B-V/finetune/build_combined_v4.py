#!/usr/bin/env python3
"""v4 合并训练集：语言部分原样继承 v3（train_combined_v3.json 已含 v3b~f 全部补丁），
真机 bbox 部分用 196 张图（113 原始采集 + 83 视频抽帧）重建并做增强。

输入：real_dataset/images + labels（YOLO，196 对）
      multi_object_dataset_jiuge/train_combined_v3.json / val_combined_v3.json 的语言样本
输出：multi_object_dataset_jiuge/train_combined_v4.json / val_combined_v4.json
      real_dataset/test.json（覆盖前备份为 test_v3.json）、images/<stem>_aug<k>.jpg

用法：python3 build_combined_v4.py [--seed 42] [--val-n 21] [--test-n 21] [--aug-per-img 3]
"""
import argparse
import json
import random
import re
from pathlib import Path

from PIL import Image, ImageEnhance

BASE = Path(__file__).parent
MO = BASE / "multi_object_dataset_jiuge"
REAL = BASE / "real_dataset"

AUG_TYPES = ("flip", "bright", "contrast", "color", "flip_bright",
             "flip_contrast", "flip_color", "bright_contrast")
FACTOR_RANGE = (0.75, 1.25)

PROMPT_TEMPLATES = [
    "请框出图中的烟雾弹。只输出一个 <box>。",
    "请检测图像中的烟雾弹并返回其边界框坐标。",
    "图中的烟雾弹在哪里？请用边界框标出。",
    "定位图中的烟雾弹位置。",
    "找出图中的烟雾弹并框出来。",
    "请标注烟雾弹的位置。",
    "识别并定位图中的烟雾弹。",
    "烟雾弹在图中的什么位置？",
]


def fix_real_labels():
    """单类化：标注 id 统一 0，非法行剔除，空标注连图一起删；classes.txt 最后重写为单类。"""
    kept_pairs, dropped = 0, []
    for lf in sorted((REAL / "labels").glob("*.txt")):
        if lf.name == "classes.txt":
            continue
        boxes = []
        for line in lf.read_text(encoding="utf-8").strip().splitlines():
            parts = line.split()
            if len(parts) != 5:
                dropped.append((lf.name, line[:40]))
                continue
            try:
                vals = [float(v) for v in parts]
            except ValueError:
                dropped.append((lf.name, line[:40]))
                continue
            boxes.append([0.0] + vals[1:])  # 单类：id 一律 0
        if not boxes:
            img = REAL / "images" / f"{lf.stem}.jpg"
            if img.exists():
                img.unlink()
            lf.unlink()
            dropped.append((lf.name, "<整文件无有效框，已删图+标注>"))
            continue
        lf.write_text("".join(f"0 {b[1]:.6f} {b[2]:.6f} {b[3]:.6f} {b[4]:.6f}\n" for b in boxes), encoding="utf-8")
        kept_pairs += 1
    (REAL / "labels" / "classes.txt").write_text("smoke\n", encoding="utf-8")
    print(f"[labels] 有效配对 {kept_pairs}，剔除异常行/空文件 {len(dropped)}: {dropped[:5]}")
    return kept_pairs


def yolo_to_1000(parts, w, h):
    _, xc, yc, bw, bh = (float(v) for v in parts)
    x1 = (xc - bw / 2) * w
    y1 = (yc - bh / 2) * h
    x2 = (xc + bw / 2) * w
    y2 = (yc + bh / 2) * h
    clamp = lambda v, hi: int(round(min(max(v, 0), hi) * 1000 / hi))
    return clamp(x1, w), clamp(y1, h), clamp(x2, w), clamp(y2, h)


def flip_box_1000(content):
    def repl(m):
        x1, y1, x2, y2 = map(int, m.groups())
        return f"<box>{1000 - x2} {y1} {1000 - x1} {y2}</box>"
    return re.sub(r"<box>(\d+)\s+(\d+)\s+(\d+)\s+(\d+)</box>", repl, content)


def make_real_sample(sid, img_rel, prompt_tpl, box, flip=False):
    assistant = f"烟雾弹位于 <box>{box[0]} {box[1]} {box[2]} {box[3]}</box>"
    if flip:
        assistant = flip_box_1000(assistant)
    return {
        "id": sid,
        "image": img_rel,
        "conversations": [
            {"role": "user", "content": f"<image>\n{prompt_tpl}"},
            {"role": "assistant", "content": assistant},
        ],
    }


def convert_real_bbox(val_n, test_n, aug_n, seed):
    """真机切 train/val/test，train 每张做 aug_n 张增强图；返回 (train, val, test) 样本。"""
    rng = random.Random(seed)
    pairs = sorted((REAL / "images").glob("*.jpg"))
    pairs = [p for p in pairs if (REAL / "labels" / f"{p.stem}.txt").exists()]
    assert len(pairs) >= val_n + test_n + 20, f"真机配对太少: {len(pairs)}"
    chosen = rng.sample(pairs, val_n + test_n)
    val_stems = {p.stem for p in chosen[:val_n]}
    test_stems = {p.stem for p in chosen[val_n:]}

    train, val, test = [], [], []
    idx = 0
    for img_path in pairs:
        with Image.open(img_path) as im:
            w, h = im.size
        box = yolo_to_1000((REAL / "labels" / f"{img_path.stem}.txt").read_text().split(), w, h)

        if img_path.stem in test_stems:
            test.append(make_real_sample(f"real_test_{img_path.stem[-6:]}", f"./real_dataset/images/{img_path.name}",
                                         PROMPT_TEMPLATES[0], box))
            continue
        if img_path.stem in val_stems:
            val.append(make_real_sample(f"real_val_{img_path.stem[-6:]}", f"./real_dataset/images/{img_path.name}",
                                        PROMPT_TEMPLATES[1 % len(PROMPT_TEMPLATES)], box))
            continue

        train.append(make_real_sample(f"real_{idx:03d}", f"./real_dataset/images/{img_path.name}",
                                      PROMPT_TEMPLATES[idx % len(PROMPT_TEMPLATES)], box))
        # 每张图取 aug_n 种增强，类型从池中不放回抽，保证单图内不重复
        types = rng.sample(AUG_TYPES, aug_n)
        for k, aug_type in enumerate(types):
            img = Image.open(img_path).convert("RGB")
            flip = "flip" in aug_type
            if flip:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
            if "bright" in aug_type:
                img = ImageEnhance.Brightness(img).enhance(rng.uniform(*FACTOR_RANGE))
            if "contrast" in aug_type:
                img = ImageEnhance.Contrast(img).enhance(rng.uniform(*FACTOR_RANGE))
            if "color" in aug_type:
                img = ImageEnhance.Color(img).enhance(rng.uniform(0.8, 1.2))
            out_path = img_path.with_name(f"{img_path.stem}_aug{k}.jpg")
            img.save(out_path, quality=92)
            aug_box = ((1000 - box[2], box[1], 1000 - box[0], box[3]) if flip else box)
            train.append(make_real_sample(f"real_{idx:03d}_aug{k}", f"./real_dataset/images/{out_path.name}",
                                          PROMPT_TEMPLATES[(idx + k + 1) % len(PROMPT_TEMPLATES)], aug_box, flip=False))
        idx += 1

    print(f"[real bbox] 共 {len(pairs)}：train {len(train)}（含增强 {len(train) - (len(pairs) - len(val_stems) - len(test_stems))}）"
          f" / val {len(val)} / test {len(test)}")
    return train, val, test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-n", type=int, default=21, help="真机 val 张数")
    ap.add_argument("--test-n", type=int, default=21, help="真机 test 张数")
    ap.add_argument("--aug-per-img", type=int, default=3, help="train 每张图增强张数")
    args = ap.parse_args()

    fix_real_labels()
    real_train, real_val, real_test = convert_real_bbox(args.val_n, args.test_n, args.aug_per_img, args.seed)

    # 语言部分：v3 是最终版（含 v3b~f 补丁），原样继承其无图样本
    tr = json.load(open(MO / "train_combined_v3.json"))
    va = json.load(open(MO / "val_combined_v3.json"))
    lang_train = [s for s in tr if not s.get("image")]
    lang_val = [s for s in va if not s.get("image")]
    print(f"[lang] 继承 v3：train {len(lang_train)}，val {len(lang_val)}")

    train_v4 = lang_train + real_train
    val_v4 = lang_val + real_val
    for name, data in (("train_combined_v4.json", train_v4), ("val_combined_v4.json", val_v4)):
        with open(MO / name, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        n_img = sum(1 for s in data if s.get("image"))
        print(f"写出 {name}: {len(data)} 条（带图 {n_img}，语言 {len(data) - n_img}）")

    test_p = REAL / "test.json"
    if test_p.exists():
        backup = REAL / "test_v3.json"
        if not backup.exists():
            backup.write_text(test_p.read_text(encoding="utf-8"), encoding="utf-8")
            print(f"原 test.json 已备份为 {backup.name}")
    with open(test_p, "w", encoding="utf-8") as f:
        json.dump(real_test, f, ensure_ascii=False, indent=1)
    print(f"写出 real_dataset/test.json: {len(real_test)} 条")


if __name__ == "__main__":
    main()
