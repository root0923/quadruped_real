# DGX Spark (GB10) 上 FM9G4B-V 环境 / 服务部署配方

服务器：192.168.1.126（用户 nvidia，SSH 公钥已配免密），Ubuntu 24.04 aarch64，
NVIDIA GB10（CUDA 13.0 驱动，sm_121），miniconda3 在 ~/miniconda3。

关键约束：**GB10 是 aarch64 + Blackwell sm_121，官方 requirements.txt 里的
torch==2.2.0 没有 ARM CUDA 版，必须用 torch 2.9.1+cu130 aarch64 wheel**
（服务器 /home/nvidia/ 下有离线 wheel：torch-2.9.1+cu130 / torchvision-0.24.1）。

## 1. conda 环境 + torch

```bash
conda create -n jezetek python=3.10 -y
~/miniconda3/envs/jezetek/bin/pip install \
  /home/nvidia/torch-2.9.1+cu130-cp310-cp310-manylinux_2_28_aarch64.whl \
  /home/nvidia/torchvision-0.24.1-cp310-cp310-manylinux_2_28_aarch64.whl \
  -i https://pypi.tuna.tsinghua.edu.cn/simple
# 验证：python -c "import torch; print(torch.cuda.is_available())"  → True
```

## 2. 其余依赖（按代码实际 import 整理的最小集）

不要直接 `pip install -r requirements.txt`：里面 vocos→torchaudio 会强制
torch==2.14.*，gradio/deepspeed 未锁版本会触发 pip 对 torch 的回溯（几分钟都
收敛不了）。分两步装，先钉死全部 2024 年代传递依赖，再 --no-deps 装 torch 相关：

```bash
# Tier A：无 torch 依赖的全部包（含 transformers/peft 的传递依赖，版本按 4.44.2 年代钉死）
# 清单见 tools/requirements_dgx_spark_tierA.txt
pip install -r requirements_dgx_spark_tierA.txt --no-build-isolation \
  -i https://pypi.tuna.tsinghua.edu.cn/simple

# Tier B：依赖 torch 的顶层包，--no-deps 防止 pip 重解析 torch
pip install transformers==4.44.2 timm==0.9.10 einops==0.8.0 \
  accelerate==0.30.1 peft==0.14.0 fairscale==0.4.0 \
  --no-deps --no-build-isolation -i https://pypi.tuna.tsinghua.edu.cn/simple

pip install deepspeed==0.12.3 --no-deps --no-build-isolation \
  -i https://pypi.tuna.tsinghua.edu.cn/simple
```

版本要点：
- typing_extensions 必须 ≥4.12（torch 2.9 要 TypeIs；官方 requirements 的 4.8.0 会 import 失败）
- huggingface_hub==0.26.5（peft 0.14 要 errors.LocalEntryNotFoundError；0.24.7 太老，
  ≥0.32 会拖进 hf-xet 新依赖链）
- numpy==1.24.4 按 requirements.txt（配 opencv 4.5.5.64）
- 清单里没有：gradio/demo、librosa/vocos/soundfile/vector-quantize（语音栈）、
  spacy/nltk/sacrebleu（NLP 评测）、decord（视频）——FM9G4B-V 代码完全没 import

## 3. 代码与模型

```bash
rsync -av --exclude='model/pytorch_model.bin' --exclude='finetune/output_*/' \
  --exclude='__pycache__/' --exclude='*.pyc' \
  FM9G4B-V/ nvidia@192.168.1.126:/home/nvidia/jezetek/FM9G4B-V/
# 基座权重服务器本来就有（/home/nvidia/models/FM9G4B-V/），拷进我们的目录：
#   cp /home/nvidia/models/FM9G4B-V/pytorch_model.bin /home/nvidia/jezetek/FM9G4B-V/model/
# LoRA（bbox 检测用）：finetune/output_combined_lora_v5/checkpoint-1500（1.3G，rsync 即可）
```

## 4. 服务

```bash
cd /home/nvidia/jezetek
./vlm_server.sh start     # /health 就绪才返回；stop/restart/status/log 同理
```

接口与 tools/mock_vlm_server.py 行为规范一致（go2_brain 的 VlmClient 对接）：
- POST /route {"prompt"} → {"response"}（路由 + BBOX 都走 FM9G4B-V + LoRA checkpoint-1500）
- POST /bbox {"query", "image_jpeg": base64} → {"response": 含 <box>0~1000</box>}
- GET  /health

真机侧连接：`ros2 run go2_brain go2_brain.py --ros-args -p vlm_url:=http://192.168.1.126:8000`
