#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
运行日志管理器 - 为每次抓取运行创建独立的日志目录

功能：
1. 为每次运行生成唯一的时间戳目录
2. 提供统一的日志文件接口
3. 管理图像、文本日志、执行记录的保存
"""
import os
import sys
from pathlib import Path
from datetime import datetime
import threading


class RunLogger:
    """运行日志管理器 - 单例模式"""

    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        # 避免重复初始化
        if hasattr(self, '_initialized'):
            return

        self._initialized = True
        from modules import config as cfg_mod
        self.base_log_dir = cfg_mod.LOG_DIR
        self.current_run_dir = None
        self.log_files = {}

        # 创建基础日志目录
        self.base_log_dir.mkdir(parents=True, exist_ok=True)

    def start_new_run(self, task_name="grasp"):
        """
        开始新的运行，创建时间戳目录

        Args:
            task_name: 任务名称（如 "grasp_flashlight"）

        Returns:
            Path: 当前运行的日志目录路径
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_name = f"{timestamp}_{task_name}"

        self.current_run_dir = self.base_log_dir / run_name
        self.current_run_dir.mkdir(parents=True, exist_ok=True)

        # 创建子目录
        (self.current_run_dir / "images").mkdir(exist_ok=True)
        (self.current_run_dir / "pointclouds").mkdir(exist_ok=True)

        # 清空旧的文件句柄
        self._close_all_files()
        self.log_files = {}

        return self.current_run_dir

    def get_log_file(self, log_name):
        """
        获取指定名称的日志文件句柄（懒加载）

        Args:
            log_name: 日志文件名（不含扩展名），如 "grasp_node", "cpp_execution"

        Returns:
            file object: 打开的文件句柄
        """
        if self.current_run_dir is None:
            raise RuntimeError("请先调用 start_new_run() 创建运行目录")

        if log_name not in self.log_files:
            log_path = self.current_run_dir / f"{log_name}.log"
            self.log_files[log_name] = open(log_path, 'a', buffering=1)  # 行缓冲

        return self.log_files[log_name]

    def log(self, log_name, message, also_print=True):
        """
        写入日志消息

        Args:
            log_name: 日志文件名
            message: 日志消息
            also_print: 是否同时打印到终端
        """
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        log_line = f"[{timestamp}] {message}\n"

        try:
            f = self.get_log_file(log_name)
            f.write(log_line)
            f.flush()
        except Exception as e:
            print(f"写入日志失败: {e}", file=sys.stderr)

        if also_print:
            print(message)

    def get_image_path(self, image_name):
        """
        获取图像保存路径

        Args:
            image_name: 图像文件名（含扩展名）

        Returns:
            Path: 完整的图像保存路径
        """
        if self.current_run_dir is None:
            raise RuntimeError("请先调用 start_new_run() 创建运行目录")

        return self.current_run_dir / "images" / image_name

    def get_pointcloud_path(self, pc_name):
        """
        获取点云保存路径

        Args:
            pc_name: 点云文件名（含扩展名）

        Returns:
            Path: 完整的点云保存路径
        """
        if self.current_run_dir is None:
            raise RuntimeError("请先调用 start_new_run() 创建运行目录")

        return self.current_run_dir / "pointclouds" / pc_name

    def save_summary(self, summary_dict):
        """
        保存运行摘要（JSON格式）

        Args:
            summary_dict: 摘要字典
        """
        if self.current_run_dir is None:
            return

        import json
        summary_path = self.current_run_dir / "summary.json"

        try:
            with open(summary_path, 'w') as f:
                json.dump(summary_dict, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"保存摘要失败: {e}", file=sys.stderr)

    def _close_all_files(self):
        """关闭所有打开的文件句柄"""
        for f in self.log_files.values():
            try:
                f.close()
            except:
                pass

    def __del__(self):
        """析构时关闭所有文件"""
        self._close_all_files()


# 全局单例
_logger = RunLogger()


def get_logger():
    """获取全局日志管理器实例"""
    return _logger
