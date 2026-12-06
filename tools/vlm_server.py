#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""九格模型（FM9G4B-V）真服务：跑在 DGX Spark 上，对接 go2_brain 的 VlmClient。

接口与 tools/mock_vlm_server.py（行为规范）完全一致：
    GET  /health                                          → {"ok": true}
    POST /route  {"prompt": str}                          → {"response": 模型原始输出 str}
    POST /bbox   {"query": str, "image_jpeg": base64}     → {"response": 含 <box> 的 str}

与 mock 的差别：本文件加载真实模型。
  - /route 走基座模型（文本输入，SYSTEM_PROMPT 由 go2_brain 拼好发来，服务器不做二次加工）。
  - /bbox 走基座 + BBOX LoRA（--lora-dir，默认 output_combined_lora_v5/checkpoint-1500），
    同一份基座权重用 peft 的 disable_adapter() 切换，不复制模型。
  - 两次解码都是贪心（sampling=False），比赛要求输出稳定可解析。

用法（DGX Spark，jezetek conda 环境）：
    ~/miniconda3/envs/jezetek/bin/python vlm_server.py                 # 0.0.0.0:8000
    ~/miniconda3/envs/jezetek/bin/python vlm_server.py --port 8100 --lora-dir ""

开机自启（可选）systemd 用户单元：
    [Unit] Description=FM9G4B-V vlm server
    [Service] ExecStart=/home/nvidia/miniconda3/envs/jezetek/bin/python /home/nvidia/jezetek/tools/vlm_server.py
              Restart=on-failure  RestartSec=5
    [Install] WantedBy=default.target
"""
import argparse
import base64
import io
import json
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from PIL import Image

MODEL_DIR = "/home/nvidia/jezetek/FM9G4B-V/model"
LORA_DIR = "/home/nvidia/jezetek/FM9G4B-V/finetune/output_combined_lora_v5/checkpoint-1500"

state_lock = threading.Lock()   # 模型加载期间挡住请求
infer_lock = threading.Lock()   # GPU 推理串行化（单卡 + KV cache，不并发）
model = None
tokenizer = None


def load_model(model_dir, lora_dir):
    global model, tokenizer
    from transformers import AutoModel, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        model_dir, trust_remote_code=True,
        attn_implementation="sdpa", torch_dtype=torch.bfloat16)
    model = model.eval().cuda()
    if lora_dir:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, lora_dir)
        model = model.eval()


def run_chat(msgs):
    """与 finetune/test_bbox_inference.py 相同的调用方式（模型默认参数）。返回模型原始文本。"""
    with infer_lock:
        res = model.chat(image=None, msgs=msgs, tokenizer=tokenizer)
    return str(res)


def handle_route(payload):
    prompt = payload["prompt"]
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt 必须是非空字符串")
    msgs = [{"role": "user", "content": [prompt]}]
    return run_chat(msgs)


def handle_bbox(payload):
    query = payload.get("query")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query 必须是非空字符串")
    raw = base64.b64decode(payload.get("image_jpeg", ""))
    if not raw:
        raise ValueError("image_jpeg 缺失")
    try:
        image = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        raise ValueError("image_jpeg 不是可解码的 JPEG")
    msgs = [{"role": "user", "content": [image, query]}]
    return run_chat(msgs)


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self):
        length = int(self.headers.get("Content-Length", "0"))
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_GET(self):
        if self.path == "/health":
            ok = model is not None
            self._send(200 if ok else 503, {"ok": ok, "mock": False})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if model is None:
            self._send(503, {"error": "模型还在加载中"})
            return
        if self.path not in ("/route", "/bbox"):
            self._send(404, {"error": "not found"})
            return
        try:
            payload = self._read_json()
        except (ValueError, KeyError) as exc:
            self._send(400, {"error": "请求不是合法 JSON: %s" % exc})
            return

        started = time.time()
        try:
            if self.path == "/route":
                response = handle_route(payload)
            else:
                response = handle_bbox(payload)
        except (KeyError, ValueError) as exc:
            self._send(400, {"error": str(exc)})
            return
        except Exception:
            traceback.print_exc()
            self._send(500, {"error": "模型推理失败，见服务器日志"})
            return

        latency = time.time() - started
        print("[vlm_server] %s (%.2fs) -> %s" % (self.path, latency, response[:120]), flush=True)
        self._send(200, {"response": response})


def main():
    global model
    parser = argparse.ArgumentParser(description="FM9G4B-V 九格模型服务（对接 go2_brain VlmClient）")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model-dir", default=MODEL_DIR)
    parser.add_argument("--lora-dir", default=LORA_DIR,
                        help="BBOX 用的 LoRA 目录；传空字符串则 bbox 也走基座")
    parsed = parser.parse_args()

    state_lock.acquire()
    threading.Thread(target=load_model, args=(parsed.model_dir, parsed.lora_dir or None),
                     daemon=True).start()
    server = ThreadingHTTPServer((parsed.host, parsed.port), Handler)
    print("[vlm_server] 监听 http://%s:%d (/route, /bbox, /health)" % (parsed.host, parsed.port), flush=True)
    print("[vlm_server] 模型: %s  LoRA: %s" % (parsed.model_dir, parsed.lora_dir or "(无，bbox 走基座)"), flush=True)

    def announce_loaded():
        global model
        state_lock.acquire()
        print("[vlm_server] 模型加载完成，开始服务", flush=True)

    threading.Thread(target=announce_loaded, daemon=True).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
