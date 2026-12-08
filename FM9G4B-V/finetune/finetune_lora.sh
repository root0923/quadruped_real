#!/bin/bash
# 九格FM9G4B-V LoRA微调脚本（基于官方finetune_ds.sh）
# 用于手电筒BBOX检测任务

# ============ GPU配置 ============
GPUS_PER_NODE=1
NNODES=1
NODE_RANK=0
MASTER_ADDR=localhost
MASTER_PORT=6012

# ============ 路径配置 ============
# 模型路径（相对路径，上三级到code目录）
MODEL="../model"

# 数据路径（检测数据 + 语义任务数据合并；v3：单类烟雾弹、无巡线、点表直给 yaw、坐标抖动）
TRAIN_DATA="./multi_object_dataset_jiuge/train_combined_v3.json"
EVAL_DATA="./multi_object_dataset_jiuge/val_combined_v3.json"

# 输出目录
OUTPUT_DIR="./output_combined_lora_v5"

# ============ 训练参数 ============
MODEL_MAX_Length=2048  # 单图像任务用2048，多图像用4096

NUM_EPOCHS=10          # 训练轮数（或使用MAX_STEPS）
MAX_STEPS=-1           # 最大训练步数（-1表示使用epochs，或设置如10000）
BATCH_SIZE=2           # 每卡批量大小
GRAD_ACCUM=4           # 梯度累积步数（有效batch=BATCH_SIZE*GRAD_ACCUM）
LEARNING_RATE=5e-5     # 学习率（降一半，缓解run间不稳定）
WARMUP_RATIO=0.01      # warmup比例（官方推荐0.01）

SAVE_STEPS=500         # 保存检查点步数
EVAL_STEPS=500         # 评估步数
LOGGING_STEPS=10       # 日志记录步数

# ============ LoRA参数 ============
USE_LORA=true          # 启用LoRA
LORA_R=16              # LoRA rank（r8容量不足导致边界案例run间摇摆）
LORA_ALPHA=32          # LoRA alpha（2倍rank，标准配置）
LORA_DROPOUT=0.05      # LoRA dropout

# LoRA目标模块（注意力 + MLP三件套，提升容量）
LORA_TARGET_MODULES='llm\..*layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))'

# ============ 微调策略 ============
TUNE_VISION=true       # 是否微调vision encoder
TUNE_LLM=false         # LoRA模式下必须为false（LLM通过LoRA调整）

# ============ 检查配置 ============
echo "=========================================="
echo "九格FM9G4B-V LoRA微调 - 手电筒BBOX检测"
echo "=========================================="
echo ""
echo "配置检查："
echo "  模型路径: $MODEL"
echo "  训练数据: $TRAIN_DATA"
echo "  验证数据: $EVAL_DATA"
echo "  输出目录: $OUTPUT_DIR"
echo ""
echo "训练参数："
echo "  训练轮数: $NUM_EPOCHS epochs (max_steps: $MAX_STEPS)"
echo "  批量大小: $BATCH_SIZE x $GRAD_ACCUM = $(($BATCH_SIZE * $GRAD_ACCUM))"
echo "  学习率: $LEARNING_RATE"
echo "  精度: bf16"
echo ""
echo "LoRA配置："
echo "  Rank: $LORA_R / Alpha: $LORA_ALPHA / Dropout: $LORA_DROPOUT"
echo "  Target Modules: q/k/v/o_proj + gate/up/down_proj"
echo "  微调Vision: $TUNE_VISION"
echo "  微调LLM: LoRA模式"
echo ""
echo "=========================================="

# 检查文件是否存在
if [ ! -d "$MODEL" ]; then
    echo "❌ 错误: 模型路径不存在: $MODEL"
    exit 1
fi

if [ ! -f "$TRAIN_DATA" ]; then
    echo "❌ 错误: 训练数据不存在: $TRAIN_DATA"
    exit 1
fi

if [ ! -f "$EVAL_DATA" ]; then
    echo "❌ 错误: 验证数据不存在: $EVAL_DATA"
    exit 1
fi

# 创建输出目录
mkdir -p $OUTPUT_DIR

# ============ 分布式配置 ============
DISTRIBUTED_ARGS="
    --nproc_per_node $GPUS_PER_NODE \
    --nnodes $NNODES \
    --node_rank $NODE_RANK \
    --master_addr $MASTER_ADDR \
    --master_port $MASTER_PORT
"

# ============ 开始训练 ============
echo ""
echo "开始训练..."
echo ""

# 确保在正确的目录（脚本已经在CPM-9G-8B/FM9G4B-V/finetune/）
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

torchrun $DISTRIBUTED_ARGS finetune.py  \
    --model_name_or_path $MODEL \
    --data_path $TRAIN_DATA \
    --eval_data_path $EVAL_DATA \
    --remove_unused_columns false \
    --label_names "labels" \
    --prediction_loss_only false \
    --bf16 true \
    --bf16_full_eval true \
    --fp16 false \
    --fp16_full_eval false \
    --do_train \
    --do_eval \
    --tune_vision $TUNE_VISION \
    --tune_llm $TUNE_LLM \
    --use_lora $USE_LORA \
    --lora_r $LORA_R \
    --lora_alpha $LORA_ALPHA \
    --lora_dropout $LORA_DROPOUT \
    --lora_target_modules "$LORA_TARGET_MODULES" \
    --model_max_length $MODEL_MAX_Length \
    --max_slice_nums 9 \
    --num_train_epochs $NUM_EPOCHS \
    --max_steps $MAX_STEPS \
    --eval_steps $EVAL_STEPS \
    --output_dir $OUTPUT_DIR \
    --logging_dir $OUTPUT_DIR/logs \
    --logging_strategy "steps" \
    --per_device_train_batch_size $BATCH_SIZE \
    --per_device_eval_batch_size $BATCH_SIZE \
    --gradient_accumulation_steps $GRAD_ACCUM \
    --evaluation_strategy "steps" \
    --save_strategy "steps" \
    --save_steps $SAVE_STEPS \
    --save_total_limit 3 \
    --learning_rate $LEARNING_RATE \
    --weight_decay 0.01 \
    --adam_beta2 0.95 \
    --warmup_ratio $WARMUP_RATIO \
    --lr_scheduler_type "cosine" \
    --logging_steps $LOGGING_STEPS \
    --gradient_checkpointing true \
    --deepspeed ds_config_zero2.json \
    --report_to "tensorboard"

# ============ 训练完成 ============
TRAIN_EXIT_CODE=$?

cd - > /dev/null  # 返回原目录

if [ $TRAIN_EXIT_CODE -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "✅ 训练完成！"
    echo "=========================================="
    echo ""
    echo "输出位置: $OUTPUT_DIR"
    echo ""
    echo "模型文件："
    echo "  - adapter_config.json (LoRA配置)"
    echo "  - adapter_model.bin (LoRA权重)"
    echo ""
    echo "可视化训练过程："
    echo "  tensorboard --logdir=$OUTPUT_DIR/logs --port=6006"
    echo ""
    echo "下一步："
    echo "  1. 使用test_bbox_model.py测试模型"
    echo "  2. 集成到比赛代码中"
    echo ""
else
    echo ""
    echo "=========================================="
    echo "❌ 训练失败 (退出码: $TRAIN_EXIT_CODE)"
    echo "=========================================="
    echo ""
    echo "请检查："
    echo "  1. 数据格式是否正确"
    echo "  2. GPU显存是否足够"
    echo "  3. 依赖包是否安装完整"
    echo ""
    exit $TRAIN_EXIT_CODE
fi
