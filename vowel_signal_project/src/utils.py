"""
工具函数模块

本模块提供项目中使用的通用工具函数，包括：
- 目录创建
- 信号归一化
- 信号加窗分帧
- 基频随机生成

涉及的信号与系统知识点：
- 窗函数用于短时分析（STFT 的基础）
- 归一化防止信号削波（采样定理的实际应用）
"""

import os
import numpy as np


def ensure_dir(dir_path: str) -> None:
    """确保目录存在，若不存在则创建。

    Args:
        dir_path: 目录路径
    """
    os.makedirs(dir_path, exist_ok=True)


def normalize_signal(signal: np.ndarray) -> np.ndarray:
    """将信号归一化到 [-1, 1] 范围。

    归一化是信号处理中的重要预处理步骤。通过对信号幅度进行缩放，
    可以避免数字系统中的削波（clipping）失真，同时保持信号的波形形状不变。
    这体现了 LTI 系统（线性时不变系统）中的比例性质：对输入信号乘以一个
    常数因子，输出也乘以相同的因子。

    Args:
        signal: 输入信号数组

    Returns:
        归一化后的信号，最大值归一化到 0.95 以避免削波
    """
    max_val = np.max(np.abs(signal))
    if max_val < 1e-12:
        return signal
    return signal / max_val * 0.95


def frame_signal(signal: np.ndarray, fs: int,
                 frame_size: float = 0.025,
                 frame_shift: float = 0.010) -> np.ndarray:
    """对信号进行加窗分帧。

    语音信号是短时平稳信号 —— 在 20-30ms 的时间窗口内可以认为其统计特性
    和频谱特性近似不变。因此语音信号处理通常需要分帧分析。

    分帧过程涉及：
    1. 将长信号按固定长度切割为若干帧
    2. 对每一帧乘以汉明窗（Hamm window），减少频谱泄漏
    3. 汉明窗在时域两端逐渐衰减到零，减少了帧边界的不连续性

    这直接关联到短时傅里叶变换（STFT）的概念：
    STFT = 对每个加窗帧分别计算傅里叶变换
    窗函数的选择影响频率分辨率（主瓣宽度）和频谱泄漏（旁瓣幅度）之间的权衡。

    Args:
        signal: 输入一维信号数组
        fs: 采样率 (Hz)
        frame_size: 帧长 (秒)，默认 25ms
        frame_shift: 帧移 (秒)，默认 10ms

    Returns:
        frames: (num_frames, frame_len) 的二维数组，每行为一帧
    """
    frame_len = int(fs * frame_size)
    frame_step = int(fs * frame_shift)
    signal_len = len(signal)

    num_frames = 1 + int(np.ceil((signal_len - frame_len) / frame_step))
    # 如果需要，在末尾补零
    pad_len = (num_frames - 1) * frame_step + frame_len - signal_len
    if pad_len > 0:
        signal = np.pad(signal, (0, pad_len), mode='constant')

    # 汉明窗：w[n] = 0.54 - 0.46*cos(2πn/(N-1))
    # 汉明窗的旁瓣衰减约为 -43 dB，比矩形窗的 -13 dB 有显著改善
    window = np.hamming(frame_len)
    frames = np.zeros((num_frames, frame_len))

    for i in range(num_frames):
        start = i * frame_step
        frames[i, :] = signal[start:start + frame_len] * window

    return frames


def random_f0(n_samples: int = 30, f0_min: float = 100.0,
              f0_max: float = 180.0, rng: np.random.Generator = None) -> np.ndarray:
    """生成随机基频数组。

    基频（F0）是声带振动的基率，决定了语音的音高。
    正常说话时，男性基频约 80-150 Hz，女性约 150-250 Hz。
    本项目统一使用 100-180 Hz 的范围进行随机变化，
    以模拟不同说话者的音高差异。

    基频变化是语音信号的一个重要自然变化源，在识别任务中
    需要检验特征提取算法对基频变化的鲁棒性。

    Args:
        n_samples: 生成的样本数量
        f0_min: 最小基频 (Hz)
        f0_max: 最大基频 (Hz)
        rng: numpy 随机数生成器

    Returns:
        f0 数组，shape = (n_samples,)
    """
    if rng is None:
        rng = np.random.default_rng()
    return rng.uniform(f0_min, f0_max, size=n_samples)
