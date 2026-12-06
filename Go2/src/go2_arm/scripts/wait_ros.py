#!/usr/bin/env python3
"""launch 里用的等待工具：等某个话题有发布者了才退出，超时返回非 0。

用法：
    wait_ros.py /arm_status 60
"""
import argparse
import sys
import time

import rclpy
from rclpy.node import Node


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("topic", help="话题名")
    parser.add_argument("timeout", type=float, nargs="?", default=60.0, help="最长等待秒数")
    parsed = parser.parse_args(args)

    rclpy.init(args=[])
    node = Node("wait_ros")
    try:
        deadline = time.monotonic() + parsed.timeout
        while rclpy.ok() and node.count_publishers(parsed.topic) < 1:
            if time.monotonic() > deadline:
                print("[wait_ros] 等待话题 %s 超时（%.0fs），它还没有发布者" % (parsed.topic, parsed.timeout),
                      file=sys.stderr, flush=True)
                return 1
            time.sleep(0.05)
        print("[wait_ros] %s 已就绪" % parsed.topic, flush=True)
        return 0
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())
