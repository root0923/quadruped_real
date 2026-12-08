#!/bin/bash
# FM9G4B-V LoRA微调 - RTX 5090 24G 适配版（基于finetune_lora.sh）
# 显存优化：expandable_segments治碎片 + batch1/accum8 + optimizer offload CPU

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# ============ GPU配置 ============
GPUS_PER_NODE=1
NNODES=1
NODE_RANK=0
MASTER_ADDR=localhost
MASTER_PORT=6012

# ============ 路径配置 ============
MODEL="../model"
TRAIN_DATA="./multi_object_dataset_jiuge/train_combined_v4.json"
EVAL_DATA="./multi_object_dataset_jiuge/val_combined_v4.json"
OUTPUT_DIR="./output_lora_real_v1"

# ============ 训练参数 ============
MODEL_MAX_Length=2048
NUM_EPOCHS=10
MAX_STEPS=-1
BATCH_SIZE=1           # 24G显存下用1，靠GRAD_ACCUM补足有效batch
GRAD_ACCUM=8           # 有效batch = 1*8 = 8，与原batch2*accum4一致
LEARNING_RATE=5e-5
WARMUP_RATIO=0.01
SAVE_STEPS=500
EVAL_STEPS=500
LOGGING_STEPS=10

# ============ LoRA参数 ============
USE_LORA=true
LORA_R=16
LORA_ALPHA=32
LORA_DROPOUT=0.05
LORA_TARGET_MODULES='llm\..*layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))'

# ============ 微调策略 ============
TUNE_VISION=true
TUNE_LLM=false

# ============ 检查配置 ============
echo "=========================================="
echo "FM9G4B-V LoRA微调 - 5090 24G 适配版"
echo "=========================================="
echo ""
echo "  模型路径: $MODEL"
echo "  训练数据: $TRAIN_DATA"
echo "  验证数据: $EVAL_DATA"
echo "  输出目录: $OUTPUT_DIR"
echo ""

if [ ! -d "$MODEL" ]; then
    echo "错误: 模型路径不存在: $MODEL"
    exit 1
fi

if [ ! -f "$TRAIN_DATA" ]; then
    echo "错误: 训练数据不存在: $TRAIN_DATA"
    exit 1
fi

if [ ! -f "$EVAL_DATA" ]; then
    echo "错误: 验证数据不存在: $EVAL_DATA"
    exit 1
fi

mkdir -p $OUTPUT_DIR

DISTRIBUTED_ARGS="
    --nproc_per_node $GPUS_PER_NODE \
    --nnodes $NNODES \
    --node_rank $NODE_RANK \
    --master_addr $MASTER_ADDR \
    --master_port $MASTER_PORT
"

echo "开始训练..."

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
    --optim adamw_bnb_8bit \
    --report_to "tensorboard"

TRAIN_EXIT_CODE=$?

if [ $TRAIN_EXIT_CODE -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "训练完成！输出: $OUTPUT_DIR"
    echo "=========================================="
else
    echo "训练退出码: $TRAIN_EXIT_CODE"
fi
