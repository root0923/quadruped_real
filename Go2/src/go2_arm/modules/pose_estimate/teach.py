"""
Teach修正：应用示教得到的修正变换
"""
import numpy as np
from pathlib import Path
from typing import Union
from modules import get_logger

log = get_logger(__name__)


def apply_correction(
    T_base_grasp: np.ndarray,
    correction_path: Union[str, Path],
) -> np.ndarray:
    """
    应用teach得到的修正变换

    Args:
        T_base_grasp: ICP估计的抓取位姿 (4, 4, base系)
        correction_path: teach保存的 T_correction.npy 路径

    Returns:
        T_target_tcp: 修正后的目标TCP位姿 (4, 4, base系)
    """
    correction_path = Path(correction_path)

    if not correction_path.exists():
        raise FileNotFoundError(f"Correction文件不存在: {correction_path}")

    T_correction = np.load(correction_path)

    if T_correction.shape != (4, 4):
        raise ValueError(
            f"Correction矩阵shape错误: {T_correction.shape}，应为(4, 4)"
        )

    # 应用修正
    T_target_tcp = T_base_grasp @ T_correction

    log.info("应用teach修正:")
    log.info(f"  T_base_grasp[0:3, 3] = {T_base_grasp[:3, 3]}")
    log.info(f"  T_target_tcp[0:3, 3] = {T_target_tcp[:3, 3]}")

    return T_target_tcp


def save_correction(
    T_base_grasp: np.ndarray,
    T_base_tcp_taught: np.ndarray,
    save_path: Union[str, Path],
) -> np.ndarray:
    """
    计算并保存teach修正变换

    Args:
        T_base_grasp: ICP预测的抓取位姿 (4, 4, base系)
        T_base_tcp_taught: 用户示教的TCP位姿 (4, 4, base系)
        save_path: 保存路径 (.npy)

    Returns:
        T_correction: 修正变换 (4, 4)
    """
    save_path = Path(save_path)

    # 计算修正
    T_correction = np.linalg.inv(T_base_grasp) @ T_base_tcp_taught

    # 保存
    save_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(save_path, T_correction)

    # 同时保存可读文本
    txt_path = save_path.with_suffix('.txt')
    with open(txt_path, 'w') as f:
        f.write("# Teach Correction Matrix\n")
        f.write("# T_correction = inv(T_base_grasp) @ T_base_tcp_taught\n")
        f.write("# Usage: T_target_tcp = T_base_grasp @ T_correction\n\n")
        f.write("T_correction =\n")
        f.write(np.array2string(T_correction, precision=6, prefix='  '))
        f.write("\n\nT_base_grasp (predicted) =\n")
        f.write(np.array2string(T_base_grasp, precision=6, prefix='  '))
        f.write("\n\nT_base_tcp_taught =\n")
        f.write(np.array2string(T_base_tcp_taught, precision=6, prefix='  '))

    log.info(f"Correction已保存: {save_path}")
    log.info(f"可读文本: {txt_path}")

    # 同时保存T_base_grasp作为参考姿态，用于run时的对称性消歧
    reference_path = save_path.parent / f"{save_path.stem}_reference.npy"
    np.save(reference_path, T_base_grasp)
    log.info(f"参考姿态已保存: {reference_path}")

    return T_correction
