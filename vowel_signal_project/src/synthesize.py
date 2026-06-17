"""
元音信号合成模块

使用"声源-滤波器模型"合成元音信号。

方法：频域直接构造（频率采样法）
1. 在频域构建目标幅度谱 = 声源谱 × 共振峰包络
2. 加随机相位模拟自然信号
3. IFFT 得到时域信号

这个方法的优势：
- 清晰展示"频域相乘 = 时域卷积"的LTI系统性质
- 共振峰在频谱中明确可见
- 无滤波器稳定性问题
- 适合教学演示

涉及的信号与系统知识点：
1. 傅里叶变换 (FFT/IFFT)
2. 卷积定理：时域卷积 ↔ 频域相乘
3. LTI 系统频率响应
4. 采样定理：fs=16000 Hz
5. 频谱分析与共振峰
"""

import numpy as np
import scipy.io.wavfile as wavfile
from typing import Dict, List

# ============================================================
# 共振峰参数
# ============================================================
# 每个元音的共振峰频率 F1, F2, F3 (Hz)
VOWEL_FORMANTS: Dict[str, List[float]] = {
    'a': [730.0, 1090.0, 2440.0],
    'e': [530.0, 1840.0, 2480.0],
    'i': [270.0, 2290.0, 3010.0],
    'o': [570.0, 840.0,  2410.0],
    'u': [300.0, 870.0,  2240.0],
}

FS: int = 16000
DURATION: float = 1.0
N_SAMPLES_PER_VOWEL: int = 30


def build_spectral_envelope(freqs: np.ndarray, formants: List[float],
                             f0: float, bandwidth: float = 60.0) -> np.ndarray:
    """构建目标幅度谱（声源谱 × 共振峰包络 × 频谱衰减）。

    幅度谱 = 声源谐波结构 × 共振峰增强 × 高频自然衰减

    1. 声源谐波结构：在 F0 整数倍处有基础能量
       使用梳状谱表示周期性声源：基频及其谐波

    2. 共振峰增强：在 F1, F2, F3 处用高斯函数增强
       模拟声道对不同频率的选择性放大

    3. 高频衰减：exp(-f / 4000)
       模拟真实语音的 -6 dB/octave 高频衰减

    这个频谱直接体现了：
    - 声源（谐波）和滤波器（共振峰）的频域关系
    - 输出频谱 = 声源频谱 × 声道频率响应
    - 不同元音的区别在于声道频率响应不同

    Args:
        freqs: 频率轴 (Hz)
        formants: 共振峰频率列表
        f0: 基频 (Hz)
        bandwidth: 共振峰带宽 (Hz)

    Returns:
        频谱幅度（非负实数）
    """
    # 基础谐波结构（声源）：在基频整数倍处有能量，幅度 1/k 衰减
    harmonic_structure = np.zeros_like(freqs)
    for k in range(1, 60):
        hf = k * f0
        if hf >= freqs[-1]:
            break
        # 找到最近的频率 bin
        idx = np.argmin(np.abs(freqs - hf))
        # 窄带能量（sinc 展宽模拟实际谐波不是完美的 delta）
        sigma_h = 8.0  # Hz，谐波的有限带宽
        # 谐波幅度以 -12 dB/oct 衰减：(1/k²)
        harmonic_structure += (1.0 / (k * k)) * np.exp(-0.5 * ((freqs - hf) / sigma_h) ** 2)

    # 共振峰增强包络（声道滤波器的频率响应）
    formant_envelope = np.ones_like(freqs)
    for fc in formants:
        if fc > freqs[-1] or fc < freqs[0]:
            continue
        # 高斯共振峰
        g = np.exp(-0.5 * ((freqs - fc) / bandwidth) ** 2)
        # 增强幅度：+35 dB = 56x 线性增益（强共振峰，主导频谱）
        formant_envelope += 55.0 * g

    # 高频衰减：exp(-f / 4000)，约 -6 dB/octave
    spectral_tilt = np.exp(-freqs / 4000.0)

    # 组合：声源结构 × 共振峰增强 × 高频衰减
    envelope = harmonic_structure * formant_envelope * spectral_tilt

    # 添加基底噪声地板（避免完全为零）
    noise_floor = np.max(envelope) * 0.001
    envelope = np.maximum(envelope, noise_floor)

    return envelope


def synthesize_vowel(vowel: str, f0: float, duration: float = DURATION,
                     fs: int = FS, noise_level: float = 0.003) -> np.ndarray:
    """使用频域法合成单个元音信号。

    算法流程：
    1. 在频域构建目标幅度谱 |Y(f)|
       = harmonic_structure(f) × formant_envelope(f) × spectral_tilt(f)

    2. 给幅度谱添加随机相位（模拟自然信号的非零相位特性）

    3. Y(f) = |Y(f)| × exp(j × φ_random(f))

    4. IFFT 回到时域

    这体现了 LTI 系统分析的核心思想：
    - 在频域设计系统响应（幅度和相位）
    - 通过 IFFT 得到时域信号
    - 时域信号的特征由频域响应决定

    为什么不同元音听起来不同？
    因为 formant_envelope(f) 不同 → |Y(f)| 的峰值位置不同
    → 时域波形的周期内包络不同 → 听起来音色不同

    Args:
        vowel: 元音标签
        f0: 基频 (Hz)
        duration: 时长 (秒)
        fs: 采样率 (Hz)
        noise_level: 加性噪声水平

    Returns:
        合成的元音信号
    """
    if vowel not in VOWEL_FORMANTS:
        raise ValueError(f"Unknown vowel: {vowel}")

    formants = VOWEL_FORMANTS[vowel]
    num_samples = int(fs * duration)

    # 频域参数
    freqs = np.fft.rfftfreq(num_samples, d=1/fs)

    # 步骤 1: 构建幅度谱
    magnitude = build_spectral_envelope(freqs, formants, f0, bandwidth=60.0)

    # 步骤 2: 随机相位
    rng = np.random.default_rng(int(f0 * 1000 + hash(vowel) % 10000))
    phase = rng.uniform(0, 2 * np.pi, size=len(freqs))

    # DC 和 Nyquist 的相位为 0（保证实信号）
    phase[0] = 0.0
    if len(freqs) > 1:
        phase[-1] = 0.0

    # 步骤 3: 构建复数频谱
    complex_spectrum = magnitude * np.exp(1j * phase)

    # 步骤 4: IFFT
    signal = np.fft.irfft(complex_spectrum, n=num_samples)

    # ---- 后处理 ----
    # 添加轻微噪声
    noise = rng.normal(0, noise_level * np.std(signal), num_samples)
    signal = signal + noise

    # 归一化
    from .utils import normalize_signal
    signal = normalize_signal(signal)

    return signal


def synthesize_all_vowels(fs: int = FS, duration: float = DURATION,
                          n_per_vowel: int = N_SAMPLES_PER_VOWEL,
                          output_dir: str = "data/generated_wav",
                          seed: int = 42) -> Dict[str, List[np.ndarray]]:
    """合成所有元音并保存 WAV 文件。

    Args:
        fs: 采样率 (Hz)
        duration: 样本时长 (秒)
        n_per_vowel: 每个元音样本数
        output_dir: WAV 输出目录
        seed: 随机种子

    Returns:
        {vowel_label: [signal1, signal2, ...]}
    """
    import os
    from .utils import ensure_dir, random_f0

    ensure_dir(output_dir)
    rng = np.random.default_rng(seed)

    all_signals: Dict[str, List[np.ndarray]] = {}

    for vowel in VOWEL_FORMANTS:
        f0_values = random_f0(n_per_vowel, 100.0, 180.0, rng)
        all_signals[vowel] = []

        for i, f0 in enumerate(f0_values):
            signal = synthesize_vowel(vowel, f0, duration, fs)
            all_signals[vowel].append(signal)

            filename = os.path.join(output_dir, f"{vowel}_{i+1:02d}.wav")
            int_signal = (signal * 32767).astype(np.int16)
            wavfile.write(filename, fs, int_signal)

        print(f"  [OK] /{vowel}/: {n_per_vowel} samples, "
              f"F0 range {f0_values.min():.1f}-{f0_values.max():.1f} Hz")

    return all_signals
