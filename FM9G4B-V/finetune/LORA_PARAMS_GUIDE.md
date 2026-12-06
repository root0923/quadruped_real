# 九格FM9G4B-V LoRA微调参数完全指南

## 📋 目录

1. [数据集格式](#数据集格式)
2. [LoRA参数详解](#lora参数详解)
3. [训练参数详解](#训练参数详解)
4. [微调策略选择](#微调策略选择)
5. [显存优化建议](#显存优化建议)
6. [使用方法](#使用方法)

---

## 📂 数据集格式

### 标准格式（官方要求）

```json
[
    {
        "id": "0",
        "image": "images/frame_0001.jpg",  // 相对于JSON文件的路径
        "conversations": [
            {
                "role": "user", 
                "content": "<image>\n请检测图像中的手电筒并返回其边界框坐标。"
            }, 
            {
                "role": "assistant", 
                "content": "手电筒位于 <box>[[x1,y1,x2,y2]]</box>"
            }
        ]
    }
]
```

### 关键点说明

| 字段 | 说明 | 要求 |
|------|------|------|
| `id` | 样本唯一标识 | 字符串，唯一即可 |
| `image` | 图像路径 | 相对于JSON文件的路径 |
| `conversations` | 对话列表 | user/assistant交替，至少2条 |
| `<image>` | 图像占位符 | 必须在第一个user消息中 |
| `<box>[[x1,y1,x2,y2]]</box>` | BBOX标签 | 0-1000归一化值 |

---

## 🎯 LoRA参数详解

### 核心参数

#### 1. `lora_r` (Rank)
**作用：** LoRA矩阵的秩，控制可训练参数量

| 值 | 参数量 | 效果 | 显存 | 适用场景 |
|----|--------|------|------|----------|
| 4 | 最少 | 较弱 | 最少 | 显存极限/快速实验 |
| 8 | 少 | 一般 | 少 | 小数据集(100-300样本) |
| 16 | 中等 | 较好 | 中等 | 中等数据集(300-500样本) |
| 32 | 较多 | 好 | 较多 | 大数据集(500-1000样本) |
| 64 | 多 | 很好 | 多 | 大数据集+高精度要求 |
| 128 | 最多 | 最好 | 最多 | 极大数据集/极高精度 |

**推荐：**
- 手电筒BBOX任务：`lora_r=16` 或 `lora_r=32`
- 显存充足时：`lora_r=64`

**公式：** 
```
LoRA参数量 ≈ 2 × lora_r × (原始层维度) × (目标层数)
```

#### 2. `lora_alpha` (Alpha)
**作用：** 缩放因子，控制LoRA更新的强度

**关系：** `scaling = lora_alpha / lora_r`

| lora_r | lora_alpha | scaling | 说明 |
|--------|------------|---------|------|
| 8 | 16 | 2.0 | 标准配置 |
| 16 | 16 | 1.0 | 保守更新 |
| 16 | 32 | 2.0 | 标准配置（推荐） |
| 32 | 64 | 2.0 | 标准配置 |
| 64 | 64 | 1.0 | 保守更新 |
| 64 | 128 | 2.0 | 激进更新 |

**推荐：**
- 通用规则：`lora_alpha = lora_r` (scaling=1.0) 或 `lora_alpha = 2 * lora_r` (scaling=2.0)
- 手电筒任务：`lora_alpha = lora_r` （与rank相等）

#### 3. `lora_dropout`
**作用：** LoRA层的dropout率，防止过拟合

| 值 | 说明 | 适用场景 |
|----|------|----------|
| 0.0 | 无dropout | 数据量大(>1000)，欠拟合风险 |
| 0.05 | 轻微正则化（推荐） | 通用场景 |
| 0.1 | 中等正则化 | 数据量少(<300)，过拟合风险 |
| 0.2 | 强正则化 | 严重过拟合 |

**推荐：** `lora_dropout=0.05`

#### 4. `lora_target_modules`
**作用：** 指定哪些模块应用LoRA

**九格FM9G4B-V的配置：**
```python
lora_target_modules = r"llm\..*layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj)"
```

**解释：**
- `llm\..*layers\.\d+` - 匹配LLM的所有层
- `self_attn` - 自注意力层
- `q_proj|k_proj|v_proj` - Query、Key、Value投影矩阵

**为什么选择这些模块？**
- ✅ Attention层是语言理解的核心
- ✅ QKV矩阵参数量大，调整效果明显
- ❌ 不调整FFN (feed-forward) 以节省显存

**可选配置：**
```python
# 只调整Query和Value（显存更少）
lora_target_modules = r"llm\..*layers\.\d+\.self_attn\.(q_proj|v_proj)"

# 调整所有线性层（显存更多，效果更好）
lora_target_modules = r"llm\..*layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)"
```

---

## ⚙️ 训练参数详解

### 1. 基础训练参数

#### `num_train_epochs`
**作用：** 训练轮数

#### `per_device_train_batch_size`
**作用：** 每个GPU的批量大小

#### `gradient_accumulation_steps`
**作用：** 梯度累积步数，模拟大批量

**有效批量大小 = batch_size × gradient_accumulation_steps × GPU数量**

#### `learning_rate`
**作用：** 学习率

| 微调类型 | 推荐学习率 | 说明 |
|---------|-----------|------|
| 全参数微调 | 1e-5 ~ 5e-5 | 较小 |
| LoRA微调 | 1e-4 ~ 5e-4 | 较大（推荐） |
| 小LoRA rank(<=8) | 3e-4 ~ 5e-4 | 更大 |
| 大LoRA rank(>=32) | 1e-4 ~ 2e-4 | 适中 |

**推荐：** `learning_rate=1e-4`

#### `warmup_ratio`
**作用：** 学习率预热比例

**推荐：** `warmup_ratio=0.03` (前3%步数线性增长学习率)

### 2. 高级训练参数

#### `model_max_length`
**作用：** 最大序列长度

#### `max_slice_nums`
**作用：** 图像切片最大数量（九格特有）

**说明：** 九格模型会将高分辨率图像切成多个patch
- 值越大，支持的图像分辨率越高
- 显存消耗也越大

**推荐：** `max_slice_nums=9` (官方默认)

#### `weight_decay`
**作用：** 权重衰减，L2正则化

**推荐：** `weight_decay=0.01` (轻微正则化)

#### `adam_beta2`
**作用：** Adam优化器的beta2参数

**推荐：** `adam_beta2=0.95` (官方默认)

#### `lr_scheduler_type`
**作用：** 学习率调度策略

#### `gradient_checkpointing`
**作用：** 梯度检查点，以时间换显存

**效果：**
- ✅ 显存减少约30-50%
- ❌ 训练速度降低约20-30%

**推荐：** `gradient_checkpointing=true` (显存紧张时必开)

---

## 🚀 使用方法

### 步骤1：准备数据

确保数据格式正确：
```json
[
    {
        "id": "0",
        "image": "images/frame_0001.jpg",
        "conversations": [
            {"role": "user", "content": "<image>\n请检测图像中的手电筒。"},
            {"role": "assistant", "content": "手电筒位于 <box>[[x1,y1,x2,y2]]</box>"}
        ]
    }
]
```

### 步骤2：修改配置

编辑 `finetune_lora.sh`：
```bash
MODEL="/root/inference/FM9G4B-V"
TRAIN_DATA="/root/flashlight_dataset_split/train.json"
EVAL_DATA="/root/flashlight_dataset_split/val.json"
```

### 步骤3：开始训练

```bash
cd /home/jzai/Documents/2026CICC第二届无人系统具身智能算法挑战赛/code/finetune

# 赋予执行权限
chmod +x finetune_lora.sh

# 开始训练
./finetune_lora.sh
```

### 步骤4：监控训练

```bash
# 新开终端
tensorboard --logdir=./output_flashlight_lora/logs --port=6006

# 浏览器访问
http://localhost:6006
```

### 步骤5：测试模型

训练完成后：
```bash
python test_bbox_model.py \
    --base_model /root/inference/FM9G4B-V \
    --lora_model ./output_flashlight_lora/checkpoint-XXX \
    --test_json /root/flashlight_dataset_split/test.json
```

---

## 📊 训练监控指标

### 关键指标

| 指标 | 说明 | 健康标准 |
|------|------|----------|
| `train_loss` | 训练损失 | 持续下降，最终<1.0 |
| `eval_loss` | 验证损失 | 跟随train_loss下降 |
| `learning_rate` | 当前学习率 | 先上升(warmup)后下降 |
| `grad_norm` | 梯度范数 | 稳定在1-10之间 |

### 过拟合判断

**信号：**
- ❌ train_loss持续下降，eval_loss不降反升
- ❌ train_loss很小(<0.1)，eval_loss很大(>2.0)

**解决方案：**
1. 增加 `lora_dropout` (0.05 → 0.1)
2. 增加 `weight_decay` (0.01 → 0.1)
3. 减少 `num_train_epochs`
4. 增加数据量

### 欠拟合判断

**信号：**
- ❌ train_loss和eval_loss都很高(>2.0)
- ❌ loss下降缓慢或停滞

**解决方案：**
1. 增加 `lora_r` (16 → 32 → 64)
2. 增加 `learning_rate` (1e-4 → 2e-4)
3. 增加 `num_train_epochs`
4. 检查数据质量

---

## ⚠️ 常见问题

### Q1: OOM (Out of Memory)
**解决方案：**
1. 减小batch_size到1
2. 增加gradient_accumulation_steps
3. 启用gradient_checkpointing
4. 减小lora_r
5. 设置tune_vision=false

### Q2: Loss不下降
**可能原因：**
1. 学习率过小 → 增大到2e-4
2. 数据格式错误 → 检查JSON格式
3. BBOX坐标超出范围 → 检查归一化

### Q3: 训练很慢
**优化方案：**
1. 关闭gradient_checkpointing（如果显存够）
2. 增大batch_size
3. 减小max_slice_nums（如果图像分辨率不高）

### Q4: 如何继续训练？
**从检查点恢复：**
脚本会自动检测最新检查点并恢复训练

### Q5: LoRA权重如何加载？
**推理时：**
```python
from peft import PeftModel

base_model = AutoModel.from_pretrained("/root/inference/FM9G4B-V")
model = PeftModel.from_pretrained(base_model, "./output_flashlight_lora/checkpoint-XXX")
```

---

## 📝 总结

### 推荐配置（手电筒BBOX任务）

```bash
# LoRA参数
lora_r=32
lora_alpha=32
lora_dropout=0.05

# 训练参数
num_train_epochs=10
per_device_train_batch_size=1
gradient_accumulation_steps=4
learning_rate=1e-4

# 微调策略
tune_vision=true
tune_llm=false
use_lora=true
```

### 预期效果

| 数据量 | 训练时间 | 预期检测率 |
|--------|---------|-----------|
| 200张 | 1-2小时 | >85% |
| 500张 | 2-4小时 | >90% |
| 1000张 | 4-8小时 | >95% |

### 下一步

1. ✅ 使用官方脚本进行LoRA微调
2. ✅ 监控训练指标，防止过拟合
3. ✅ 在测试集上评估
4. ✅ 集成到比赛代码中

---

**祝训练顺利！🚀**
