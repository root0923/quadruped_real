#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""九格模型服务器的假实现（只用标准库），用来在真服务器写好之前联调整条链路。

接口和 go2_brain 期望的一致：
    POST /route  {"prompt": str}                          → {"response": str}
    POST /bbox   {"query": str, "image_jpeg": base64}     → {"response": str}
    GET  /health                                          → {"ok": true}

规则很死：指令里带"抓"就回抓取 JSON；出现哪个导航点名就回那个点的坐标；BBOX 永远回固定框。
所以它只能验证通信和流程，不能验证模型效果。

用法：
    python3 tools/mock_vlm_server.py            # 监听 0.0.0.0:8000
    python3 tools/mock_vlm_server.py --port 8100
"""
import argparse
import base64
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

NAV_POINTS = {
    "手电筒桌子": (5.28, 3.65, 1.57),
    "手榴弹桌子": (0.03, 1.54, 1.57),
    "烟雾弹桌子": (0.05, 6.99, 1.57),
    "终点": (1.90, 8.24, 0.0),
}
FIXED_BBOX = "<box>250 200 750 800</box>"

stats = {"route": 0, "bbox": 0, "last_image_bytes": 0, "lock": threading.Lock()}
LATENCY_SEC = 0.0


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
            self._send(200, {"ok": True, "mock": True})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if LATENCY_SEC:
            time.sleep(LATENCY_SEC)
        try:
            payload = self._read_json()
            if self.path == "/route":
                response = route(payload["prompt"])
                with stats["lock"]:
                    stats["route"] += 1
            elif self.path == "/bbox":
                image = base64.b64decode(payload.get("image_jpeg", ""))
                with stats["lock"]:
                    stats["bbox"] += 1
                    stats["last_image_bytes"] = len(image)
                if not image.startswith(b"\xff\xd8"):
                    self._send(400, {"error": "image_jpeg 不是 JPEG"})
                    return
                response = FIXED_BBOX
            else:
                self._send(404, {"error": "not found"})
                return
        except (KeyError, ValueError) as exc:
            self._send(400, {"error": str(exc)})
            return
        print("[mock_vlm] %s -> %s" % (self.path, response), flush=True)
        self._send(200, {"response": response})


def route(prompt):
    """按关键词给一个任务 JSON，模仿微调后模型的输出格式。"""
    text = prompt.split("指令：")[-1]
    if "抓" in text:
        for name, target in (("手电筒", "手电筒"), ("手雷", "手榴弹"), ("手榴弹", "手榴弹"), ("烟雾弹", "烟雾弹")):
            if name in text:
                return json.dumps({"task": "grasp", "target": target}, ensure_ascii=False)
        return "not json"
    for name, (x, y, yaw) in NAV_POINTS.items():
        if name in text:
            return json.dumps({"task": "nav", "x": x, "y": y, "yaw": yaw})
    return "not json"


def main():
    parser = argparse.ArgumentParser(description="九格模型服务器的假实现")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parsed = parser.parse_args()

    server = ThreadingHTTPServer((parsed.host, parsed.port), Handler)
    print("[mock_vlm] 假的大模型服务已启动: http://%s:%d  (/route, /bbox, /health)"
          % (parsed.host, parsed.port), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
