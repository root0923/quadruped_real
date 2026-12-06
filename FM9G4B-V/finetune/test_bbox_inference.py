#!/usr/bin/env python3
"""
九格 FM9G4B-V BBOX 推理测试脚本
用于测试集图片的 bbox 推理和可视化
"""

import os
import re
import json
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoModel, AutoTokenizer
from tqdm import tqdm


def parse_bbox_from_response(response: str) -> Optional[List[float]]:
    """
    从模型响应中解析 bbox 坐标

    Args:
        response: 模型原始回答，例如 "<box>390 125 876 499</box>"

    Returns:
        归一化 bbox [x1, y1, x2, y2] (0-1000 范围)，解析失败返回 None
    """
    pattern = r'<box>\s*\[?(\d+)[,\s]+(\d+)[,\s]+(\d+)[,\s]+(\d+)\]?\s*</box>'
    match = re.search(pattern, response)

    if match:
        x1, y1, x2, y2 = map(float, match.groups())
        return [x1, y1, x2, y2]

    # 尝试更宽松的匹配
    pattern2 = r'<box>.*?(\d+).*?(\d+).*?(\d+).*?(\d+).*?</box>'
    match2 = re.search(pattern2, response)

    if match2:
        x1, y1, x2, y2 = map(float, match2.groups())
        return [x1, y1, x2, y2]

    return None


OBJECT_LABELS = ["手电筒", "手雷", "烟雾弹"]


def get_object_label(sample: Dict) -> Optional[str]:
    """从样本的 ground truth prompt 中提取物体标签"""
    text = sample['conversations'][0]['content']
    for obj in OBJECT_LABELS:
        if obj in text:
            return obj
    return None


def norm_to_pixel(norm_box: List[float], image_size: Tuple[int, int]) -> List[int]:
    """
    将归一化坐标转换为像素坐标

    Args:
        norm_box: [x1, y1, x2, y2] 归一化坐标 (0-1000)
        image_size: (width, height) 图片尺寸

    Returns:
        [x1, y1, x2, y2] 像素坐标
    """
    width, height = image_size
    x1 = int(norm_box[0] / 1000 * width)
    y1 = int(norm_box[1] / 1000 * height)
    x2 = int(norm_box[2] / 1000 * width)
    y2 = int(norm_box[3] / 1000 * height)
    return [x1, y1, x2, y2]


def visualize_bbox(image: Image.Image, bbox: List[int],
                   label: str = "手电筒", color: str = "red") -> Image.Image:
    """
    在图片上绘制 bbox

    Args:
        image: PIL Image
        bbox: [x1, y1, x2, y2] 像素坐标
        label: 标签文本
        color: 框的颜色

    Returns:
        绘制了 bbox 的图片
    """
    draw = ImageDraw.Draw(image)
    x1, y1, x2, y2 = bbox

    # 绘制矩形框
    draw.rectangle([x1, y1, x2, y2], outline=color, width=3)

    # 绘制标签
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
    except:
        font = ImageFont.load_default()

    text_bbox = draw.textbbox((x1, y1 - 25), label, font=font)
    draw.rectangle(text_bbox, fill=color)
    draw.text((x1, y1 - 25), label, fill="white", font=font)

    return image


def load_model(model_path: str, lora_path: Optional[str] = None):
    """
    加载模型（支持基础模型 + LoRA）

    Args:
        model_path: 基础模型路径
        lora_path: LoRA adapter 路径（可选）

    Returns:
        model, tokenizer
    """
    print(f"加载模型: {model_path}")

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        model_path,
        trust_remote_code=True,
        attn_implementation='sdpa',
        torch_dtype=torch.bfloat16
    )

    # 如果指定了 LoRA 路径，加载 LoRA adapter
    if lora_path and os.path.exists(lora_path):
        print(f"加载 LoRA adapter: {lora_path}")
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, lora_path)
        model = model.merge_and_unload()  # 合并 LoRA 权重

    model = model.eval().cuda()
    print("模型加载完成")

    return model, tokenizer


def infer_bbox(model, tokenizer, image: Image.Image, prompt: str) -> Dict:
    """
    推理单张图片的 bbox

    Args:
        model: 模型
        tokenizer: tokenizer
        image: PIL Image
        prompt: 推理 prompt

    Returns:
        结果字典，包含 ok, answer, box_norm, box_xyxy 等字段
    """
    msgs = [{'role': 'user', 'content': [image, prompt]}]

    try:
        answer = model.chat(
            image=None,
            msgs=msgs,
            tokenizer=tokenizer
        )

        # 解析 bbox
        box_norm = parse_bbox_from_response(answer)

        if box_norm is None:
            return {
                "ok": False,
                "query": prompt,
                "answer": answer,
                "box_norm": None,
                "box_xyxy": None,
                "image_size": image.size,
                "error": "BOX_PARSE_FAILED"
            }

        # 转换为像素坐标
        box_xyxy = norm_to_pixel(box_norm, image.size)

        return {
            "ok": True,
            "query": prompt,
            "answer": answer,
            "box_norm": box_norm,
            "box_xyxy": box_xyxy,
            "image_size": list(image.size),
            "error": None
        }

    except Exception as e:
        return {
            "ok": False,
            "query": prompt,
            "answer": None,
            "box_norm": None,
            "box_xyxy": None,
            "image_size": list(image.size),
            "error": str(e)
        }


def main():
    parser = argparse.ArgumentParser(description="九格 FM9G4B-V BBOX 推理测试")
    parser.add_argument("--model_path", type=str,
                        default="../model",
                        help="基础模型路径")
    parser.add_argument("--lora_path", type=str,
                        default="./output_combined_lora_v5/checkpoint-1500",
                        help="LoRA adapter 路径")
    parser.add_argument("--test_data", type=str,
                        default="./multi_object_dataset_jiuge/test.json",
                        help="测试数据路径")
    parser.add_argument("--output_dir", type=str,
                        default="./test_combined_results",
                        help="结果输出目录")
    parser.add_argument("--no_lora", action="store_true",
                        help="不加载 LoRA，只使用基础模型")

    args = parser.parse_args()

    # 解析路径（支持相对路径）
    script_dir = Path(__file__).parent
    model_path = (script_dir / args.model_path).resolve()
    lora_path = None if args.no_lora else (script_dir / args.lora_path).resolve()
    test_data_path = (script_dir / args.test_data).resolve()
    output_dir = (script_dir / args.output_dir).resolve()

    # 创建输出目录
    output_dir.mkdir(parents=True, exist_ok=True)
    vis_dir = output_dir / "visualizations"
    vis_dir.mkdir(exist_ok=True)

    print("="*60)
    print("九格 FM9G4B-V BBOX 推理测试")
    print("="*60)
    print(f"基础模型: {model_path}")
    print(f"LoRA 路径: {lora_path if lora_path else '不使用'}")
    print(f"测试数据: {test_data_path}")
    print(f"输出目录: {output_dir}")
    print(f"推理 prompt 格式: 请框出图中的<物体>。只输出一个 <box>。")
    print("="*60)

    # 加载模型
    model, tokenizer = load_model(str(model_path), str(lora_path) if lora_path else None)

    # 加载测试数据
    print(f"\n加载测试数据: {test_data_path}")
    with open(test_data_path, 'r', encoding='utf-8') as f:
        test_data = json.load(f)
    print(f"测试样本数: {len(test_data)}")

    # 推理并保存结果
    results = []
    success_count = 0

    print("\n开始推理...")
    for sample in tqdm(test_data, desc="推理进度"):
        sample_id = sample['id']
        image_path = script_dir / sample['image']

        # 加载图片
        if not image_path.exists():
            print(f"警告: 图片不存在 {image_path}")
            continue

        image = Image.open(image_path).convert('RGB')

        # 根据样本的物体标签构造 prompt
        obj_label = get_object_label(sample)
        if obj_label is None:
            print(f"警告: 样本 {sample_id} 无法识别物体标签，跳过")
            continue
        prompt = f"请框出图中的{obj_label}。只输出一个 <box>。"

        # 推理
        result = infer_bbox(model, tokenizer, image, prompt)
        result['id'] = sample_id
        result['object'] = obj_label
        result['image'] = str(image_path.relative_to(script_dir))

        # 如果有 ground truth，添加到结果中
        if 'conversations' in sample and len(sample['conversations']) > 1:
            gt_answer = sample['conversations'][1]['content']
            gt_box = parse_bbox_from_response(gt_answer)
            result['ground_truth_norm'] = gt_box
            if gt_box:
                result['ground_truth_xyxy'] = norm_to_pixel(gt_box, image.size)

        results.append(result)

        # 可视化
        if result['ok']:
            success_count += 1
            vis_image = image.copy()

            # 绘制预测框（红色）
            vis_image = visualize_bbox(vis_image, result['box_xyxy'],
                                      label="Pred", color="red")

            # 如果有 ground truth，绘制 GT 框（绿色）
            if 'ground_truth_xyxy' in result:
                vis_image = visualize_bbox(vis_image, result['ground_truth_xyxy'],
                                          label="GT", color="green")

            # 保存可视化图片
            vis_path = vis_dir / f"{sample_id}_result.jpg"
            vis_image.save(vis_path)

    # 保存 JSON 结果
    results_path = output_dir / "results.json"
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # 统计
    print("\n" + "="*60)
    print("推理完成！")
    print("="*60)
    print(f"总样本数: {len(results)}")
    print(f"成功: {success_count}")
    print(f"失败: {len(results) - success_count}")
    print(f"成功率: {success_count / len(results) * 100:.2f}%")
    print(f"\n结果保存在: {output_dir}")
    print(f"  - JSON 结果: {results_path}")
    print(f"  - 可视化图片: {vis_dir}")
    print("="*60)


if __name__ == "__main__":
    main()
