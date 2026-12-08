#!/usr/bin/env python3
"""构建单类别(烟雾弹)语言+bbox 合并训练集 v3（lora_v5 的 train_combined_v2.json 迭代版）。

需求：
  1. bbox 只用真机烟雾弹（sim 图一律不用），classes.txt 单类；
  2. 语言数据删除 line_follow 样本，格式说明里删掉巡线行；
  3. 去掉 yaw 规则约束：删除"规则：...yaw..."行，导航点表直接给 (x, y, yaw)；
  4. 废弃物资编号约定：删除"已知物资"段，指令里"X号物资/存储点"改写为物资名；
  5. 真机切 train/val/test = 89/12/12（seed 固定），train 部分每张生成 3 张增强图
     （水平翻转镜像 box、亮度、对比度、饱和度及组合），val/test 用原图。

输入：multi_object_dataset_jiuge/train_combined_v2.json / val_combined.json（语言部分）
      real_dataset/images + labels（YOLO，标完未清洗）
输出：multi_object_dataset_jiuge/train_combined_v3.json / val_combined_v3.json
      real_dataset/test.json、labels/classes.txt（单类重写）、标注 id 归一化为 0、
      real_dataset/images/<stem>_aug<k>.jpg（增强图）

用法：python3 build_combined_v3.py [--seed 42] [--val-n 12] [--test-n 12] [--aug-per-img 3]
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

# 与 convert_multi_to_jiuge_bbox_format.py 一致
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

NUM_RE = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)(?![\d.])")
POINT_RE = re.compile(r'^(\s*-\s*"[^"]+":\s*)\(([-\d.]+),\s*([-\d.]+)\)(\s*)$')
INLINE_POINT_RE = re.compile(r'"([^"]+)"=\(([-\d.]+),\s*([-\d.]+)\)')
LINE_FOLLOW_SPEC_RE = re.compile(r"^[ \t]*巡线\s*\{.*\n?", re.M)
# 物资编号约定已废弃：指令里的编号引用一律改写为物资名
SUPPLY_BY_NUM = {"一号": "军用手电筒", "二号": "手雷", "三号": "烟雾弹",
                 "1号": "军用手电筒", "2号": "手雷", "3号": "烟雾弹"}
NUM_SUPPLY_RE = re.compile(r"(一号|二号|三号|1号|2号|3号)(?:物资|存储点)?")
# 点名统一：别名/编号点名对齐到统一规范名；通道区名字取得更笼统，
# 把"走廊"并进名字本身，指令提 通道/障碍/拐角区/走廊 任一都能按子串命中
CANONICAL_CORRIDOR = "通道/障碍/战术拐角区/走廊"
POINT_NAME_RENAME = {"一号物资桌": "手电筒桌子", "三号物资桌": "烟雾弹桌子",
                     "走廊": CANONICAL_CORRIDOR,
                     "通道/障碍/战术拐角区": CANONICAL_CORRIDOR,
                     "手榴弹桌": "手榴弹桌子", "目的地": "终点"}
END_COORDS = [(2.86, 8.24), (2.82, 8.28)]
END_NAMES = ("终点", "目的地", "终点线", "终点区域", "最终目的地")


def extract_rule_yaws(rule_text):
    nums = NUM_RE.findall(rule_text)
    assert len(nums) >= 2, f"规则句数字解析失败: {rule_text}"
    return float(nums[0]), float(nums[1])


def is_end_point(name, x, y):
    return name in END_NAMES or any(
        abs(x - ex) < 0.05 and abs(y - ey) < 0.05 for ex, ey in END_COORDS)


def rewrite_language(content, rng, jitter=0.25):
    """语言 prompt 改造：删规则行、点表注入 yaw 并对坐标做随机抖动（列表式/行内式）、删巡线格式说明行。

    返回 (新 prompt, point_rows)；point_rows 每项 (name, old_x, old_y, new_x, new_y, yaw)，
    供调用方把 nav assistant 的 x/y 同步成抖动后的值。终点身份按原始坐标判定。
    """
    lines = content.splitlines()
    end_yaw = other_yaw = None
    rule_idx = None
    for i, line in enumerate(lines):
        if line.lstrip().startswith("规则："):
            rule_idx = i
            # 规则句可能和"只返回 JSON："同行（eval prompts），只删规则句本身
            end_yaw, other_yaw = extract_rule_yaws(line)
            break
    assert rule_idx is not None, "prompt 里找不到规则行"
    rule_line = lines[rule_idx]
    # 规则整行都是 yaw 约束，可能含多句话；只有"只返回 JSON："这类后续内容要保留
    if "只返回" in rule_line:
        lines[rule_idx] = rule_line[rule_line.index("只返回"):].strip()
    else:
        del lines[rule_idx]

    def jittered(x, y):
        return (round(float(x) + rng.uniform(-jitter, jitter), 2),
                round(float(y) + rng.uniform(-jitter, jitter), 2))

    point_rows = []
    for i, line in enumerate(lines):
        m = POINT_RE.match(line)
        if m:
            old_name = re.search(r'"([^"]+)"', line).group(1)
            name = POINT_NAME_RENAME.get(old_name, old_name)
            ox, oy = float(m.group(2)), float(m.group(3))
            nx, ny = jittered(ox, oy)
            yaw = end_yaw if is_end_point(name, ox, oy) else other_yaw
            lead = m.group(1).split('"')[0]  # 保留缩进与"- "前缀，点名用改名后的
            lines[i] = f'{lead}"{name}": ({nx:g}, {ny:g}, {yaw:g})'
            point_rows.append((name, ox, oy, nx, ny, yaw))
            continue
        if "已知导航点" in line and INLINE_POINT_RE.search(line):
            pts = INLINE_POINT_RE.findall(line)
            assert pts, "行内点表解析失败: " + line[:80]
            parts = line.split('"', 1)[0]
            rebuilt = []
            for name, x, y in pts:
                name = POINT_NAME_RENAME.get(name, name)
                ox, oy = float(x), float(y)
                nx, ny = jittered(ox, oy)
                yaw = end_yaw if is_end_point(name, ox, oy) else other_yaw
                rebuilt.append(f'"{name}"=({nx:g}, {ny:g}, {yaw:g})')
                point_rows.append((name, ox, oy, nx, ny, yaw))
            lines[i] = parts + "、".join(rebuilt)

    assert point_rows, "点表行解析失败"

    # 删除"已知物资"段：物资编号约定废弃，导航点表名 + 指令里的物资名已足够定位
    for i, line in enumerate(lines):
        if "已知物资" not in line:
            continue
        inline = re.split(r"已知物资[：:]", line, 1)[1].strip()
        j = i + 1
        if not inline:
            while j < len(lines) and (lines[j].strip() == "" or re.match(r"^\s*(\||-\s)", lines[j])):
                j += 1
        del lines[i:j]
        break

    # 指令里的"X号物资/存储点"改写为物资名（如"去二号物资放置点"→"去手雷放置点"）
    for i, line in enumerate(lines):
        if line.lstrip().startswith("指令："):
            lines[i] = NUM_SUPPLY_RE.sub(
                lambda m: SUPPLY_BY_NUM[m.group(1)], line)
            break

    # 抓取 target 输出规范：物资表已删，规范名失去上下文锚点，
    # 模型会回显指令同义词（手榴弹）或点名（手榴弹桌子），这里显式约束可输出的 target
    for i, line in enumerate(lines):
        if line.lstrip().startswith("只返回"):
            lines.insert(i, "抓取目标只能输出：军用手电筒 / 手雷 / 烟雾弹")
            break
    else:
        raise AssertionError("prompt 里找不到'只返回 JSON：'行")

    text = "\n".join(lines)
    text = LINE_FOLLOW_SPEC_RE.sub("", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"
    return text, point_rows


def nav_sync(assistant, rows, sid=""):
    """nav 样本 assistant 的 x/y 同步到抖动后的点表坐标，并校验 yaw 一致。"""
    try:
        j = json.loads(assistant)
    except json.JSONDecodeError:
        return assistant, False
    if not isinstance(j, dict) or j.get("task") != "nav":
        return assistant, False
    hit = [r for r in rows if abs(r[1] - j["x"]) < 0.02 and abs(r[2] - j["y"]) < 0.02]
    assert len(hit) == 1, f"nav assistant ({j['x']},{j['y']}) 在点表中无唯一点: {sid}"
    _, _, _, nx, ny, yaw = hit[0]
    assert abs(yaw - j["yaw"]) < 1e-6, f"nav yaw 与点表不一致: {sid}"
    j["x"], j["y"] = nx, ny
    return json.dumps(j, ensure_ascii=False), True


def convert_language(samples, label, rng):
    out, n_line_follow, n_nav = [], 0, 0
    for s in samples:
        a = s["conversations"][1]["content"]
        if '"line_follow"' in a:
            n_line_follow += 1
            continue
        prompt, rows = rewrite_language(s["conversations"][0]["content"], rng)
        assistant, is_nav = nav_sync(a, rows, s.get("id", ""))
        n_nav += int(is_nav)
        out.append({
            "id": s.get("id", ""),
            "conversations": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": assistant},
            ],
        })
    print(f"[{label}] 语言 {len(samples)} -> {len(out)}（删 line_follow {n_line_follow}，nav 校验 {n_nav} 通过）")
    return out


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
    ap.add_argument("--val-n", type=int, default=12, help="真机 val 张数")
    ap.add_argument("--test-n", type=int, default=12, help="真机 test 张数")
    ap.add_argument("--aug-per-img", type=int, default=3, help="train 每张图增强张数")
    args = ap.parse_args()

    fix_real_labels()
    real_train, real_val, real_test = convert_real_bbox(args.val_n, args.test_n, args.aug_per_img, args.seed)
    rng = random.Random(args.seed)

    tr = json.load(open(MO / "train_combined_v2.json"))
    va = json.load(open(MO / "val_combined.json"))
    lang_train = convert_language([s for s in tr if not s.get("image")], "train 语言", rng)
    lang_val = convert_language([s for s in va if not s.get("image")], "val 语言", rng)

    train_v3 = lang_train + real_train
    val_v3 = lang_val + real_val
    for name, data in (("train_combined_v3.json", train_v3), ("val_combined_v3.json", val_v3)):
        with open(MO / name, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        n_img = sum(1 for s in data if s.get("image"))
        print(f"写出 {name}: {len(data)} 条（带图 {n_img}，语言 {len(data) - n_img}）")
    with open(REAL / "test.json", "w", encoding="utf-8") as f:
        json.dump(real_test, f, ensure_ascii=False, indent=1)
    print(f"写出 real_dataset/test.json: {len(real_test)} 条")

    ev_p = BASE / "instruction_eval" / "eval_prompts.json"
    if ev_p.exists():
        ev = json.load(open(ev_p))
        kept, n_nav = [], 0
        for s in ev:
            convs = s.get("conversations", [])
            if len(convs) < 2:
                continue
            if '"line_follow"' in convs[1]["content"]:
                continue
            if "规则：" in convs[0]["content"]:
                prompt, rows = rewrite_language(convs[0]["content"], rng)
                assistant, is_nav = nav_sync(convs[1]["content"], rows, s.get("id", ""))
                n_nav += int(is_nav)
                s = dict(s)
                s["conversations"] = [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": assistant},
                ]
            kept.append(s)
        with open(BASE / "instruction_eval" / "eval_prompts_v2.json", "w", encoding="utf-8") as f:
            json.dump(kept, f, ensure_ascii=False, indent=1)
        print(f"写出 instruction_eval/eval_prompts_v2.json: {len(kept)}（原 {len(ev)}，nav 同步 {n_nav}）")


if __name__ == "__main__":
    main()
