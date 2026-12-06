"""
Name test
Date 2025/3/5 13:39
Version 1.0
TODO:推理
"""

import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoModel, AutoTokenizer
import re

if __name__ == '__main__':
    prompt = f"""
    请框出图中的手电筒。只输出一个 <box>。
    """

    model_file = '/home/jzai/Documents/2026CICC第二届无人系统具身智能算法挑战赛/code/inference/FM9G4B-V'
    model = AutoModel.from_pretrained(model_file, trust_remote_code=True,
        attn_implementation='sdpa', torch_dtype=torch.bfloat16)
    model = model.eval().cuda()
    tokenizer = AutoTokenizer.from_pretrained(model_file, trust_remote_code=True)

    image = Image.open('flash_light.jpg').convert('RGB')

    msgs = [{'role': 'user', 'content': [image, prompt]}]

    res = model.chat(
        image=None,
        msgs=msgs,
        tokenizer=tokenizer
    )
    print("\n", "="*100, "\n")
    print(res)

    # ========== 新增：解析 bbox、归一化坐标转像素、保存标注图 ==========
    match = re.search(r'<box>\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s*</box>', res)
    if match:
        # 1. 模型输出的 0-1000 归一化坐标
        norm_x1, norm_y1, norm_x2, norm_y2 = map(int, match.groups())

        # 2. 转换为像素坐标：pixel = norm / 1000 * 图像尺寸
        img_w, img_h = image.size
        x1 = int(norm_x1 / 1000 * img_w)
        y1 = int(norm_y1 / 1000 * img_h)
        x2 = int(norm_x2 / 1000 * img_w)
        y2 = int(norm_y2 / 1000 * img_h)

        # 3. 裁剪到图像范围内，防止越界
        x1 = max(0, min(x1, img_w))
        y1 = max(0, min(y1, img_h))
        x2 = max(0, min(x2, img_w))
        y2 = max(0, min(y2, img_h))

        print(f"归一化坐标: ({norm_x1}, {norm_y1}, {norm_x2}, {norm_y2})")
        print(f"像素坐标:   ({x1}, {y1}, {x2}, {y2}), 图像尺寸: {img_w}x{img_h}")

        # 4. 在副本上标注，不改动原图
        img_draw = image.copy()
        draw = ImageDraw.Draw(img_draw)

        # 画矩形框（红色，宽度 4 像素）
        draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=4)

        # 标签文字
        label = "flashlight"
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
        except IOError:
            font = ImageFont.load_default()

        text_bbox = draw.textbbox((x1, y1), label, font=font)
        text_w = text_bbox[2] - text_bbox[0]
        text_h = text_bbox[3] - text_bbox[1]
        draw.rectangle([x1, y1 - text_h - 8, x1 + text_w + 6, y1], fill=(255, 0, 0))
        draw.text((x1 + 3, y1 - text_h - 6), label, fill=(255, 255, 255), font=font)

        # 5. 保存结果
        img_draw.save('flash_light_result.jpg')
        print("标注结果已保存到 flash_light_result.jpg")
    else:
        print("未在输出中解析到 <box>，请检查模型返回：", res)    