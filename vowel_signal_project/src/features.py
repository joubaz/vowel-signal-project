"""
特征提取模块

从元音信号中提取共振峰特征（F1, F2, F3）。

核心方法：倒谱平滑 + 频谱包络峰检测
备选方法：LPC 极点分析（适合周期性强的信号）

涉及的信号与系统知识点：
1. 傅里叶变换 (FFT)：时域→频域，分析频谱结构
2. 倒谱分析：分离声源与声道（卷积→加法）
3. 频谱包络估计：提取共振峰结构
4. LPC 全极点模型：声道系统建模
5. 共振峰理论：F1/F2 与元音音色的关系
6. 预加重：补偿高频衰减，平衡频谱
"""

import numpy as np
from typing import List, Optional, Tuple
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks


# ============================================================
# 共振峰频率范围约束 (Hz)
# ============================================================
# 基于语音声学理论的 F1/F2/F3 典型范围
# F1: 与开口度相关, 200-1000 Hz
# F2: 与舌位前后相关, 600-2800 Hz
# F3: 与音色细节相关, 1800-4000 Hz
# 这些范围来自 Peterson & Barney (1952) 和 Hillenbrand et al. (1995)
FORMANT_RANGES = {
    'F1': (180.0, 1100.0),
    'F2': (600.0, 3000.0),
    'F3': (1800.0, 4000.0),
}

# 共振峰间最小间隔 (Hz)，防止检测到同一共振峰的旁瓣
MIN_FORMANT_SEPARATION = 120.0


def estimate_spectral_envelope_cepstral(mag_db: np.ndarray,
                                         freqs: np.ndarray,
                                         fs: int,
                                         n_fft: int,
                                         lifter_cutoff_ms: float = 2.5
                                         ) -> np.ndarray:
    """使用倒谱平滑法估计频谱包络。

    原理：
    1. 语音信号 = 声源信号 * 声道冲激响应（时域卷积）
    2. 取对数：log|S(w)| = log|G(w)| + log|H(w)|  （卷积变加法）
    3. IFFT → 倒谱域：声源（高倒谱频率）和声道（低倒谱频率）分离
    4. 低通 lifter（保留低倒谱频率）→ 仅保留声道分量
    5. FFT → 平滑的频谱包络（共振峰结构）

    这体现了"同态滤波"的核心思想：
    将卷积关系通过取对数变为加法关系，再用线性滤波器分离。

    Args:
        mag_db: 对数幅度谱 (dB)
        freqs: 频率轴 (Hz)
        fs: 采样率 (Hz)
        n_fft: FFT 点数
        lifter_cutoff_ms: lifter 截止时间 (ms)，控制平滑程度
                          越小越平滑，越大保留越多细节
                          默认 2.5ms 适合提取共振峰包络

    Returns:
        平滑后的对数幅度谱 (dB)
    """
    # 转换为线性幅度
    mag_linear = 10.0 ** (mag_db / 20.0)

    # 构建对称频谱用于实数 IFFT
    # rfft 频谱只包含正频率，构建完整对称谱
    n_rfft = len(mag_db)
    full_mag = np.zeros(n_fft)
    full_mag[:n_rfft] = mag_linear
    # 对称部分（对于实数 IFFT，后半部分与前半部分共轭对称）
    for k in range(1, n_rfft - 1):
        full_mag[n_fft - k] = mag_linear[k]

    # 对数幅度
    log_mag = np.log(np.maximum(full_mag, 1e-12))

    # IFFT → 倒谱
    cepstrum = np.fft.ifft(log_mag).real

    # Lifter: 低通滤波（保留低倒谱频率 = 声道信息）
    lifter_samples = int(lifter_cutoff_ms / 1000.0 * fs)
    lifter_samples = max(2, min(lifter_samples, n_fft // 4))

    liftered = np.zeros_like(cepstrum)
    liftered[0] = cepstrum[0]  # DC
    liftered[1:lifter_samples] = cepstrum[1:lifter_samples]
    # 对称 lifter（倒谱的对称性）
    liftered[n_fft - lifter_samples + 1:n_fft] = cepstrum[n_fft - lifter_samples + 1:n_fft]

    # FFT → 平滑对数谱
    smooth_log = np.fft.fft(liftered).real
    smooth_db = 20.0 * np.log10(np.maximum(np.exp(smooth_log[:n_rfft]), 1e-12))

    return smooth_db


def estimate_spectral_envelope_ma(mag_db: np.ndarray,
                                   freqs: np.ndarray,
                                   fs: int,
                                   n_fft: int,
                                   smooth_hz: float = 150.0
                                   ) -> np.ndarray:
    """使用滑动平均法估计频谱包络（备用方法）。

    滑动平均在频域相当于低通滤波，去除快变化的谐波结构，
    保留慢变化的共振峰包络。

    Args:
        mag_db: 对数幅度谱 (dB)
        freqs: 频率轴 (Hz)
        fs: 采样率 (Hz)
        n_fft: FFT 点数
        smooth_hz: 平滑窗口宽度 (Hz)

    Returns:
        平滑后的对数幅度谱 (dB)
    """
    freq_res = fs / n_fft  # Hz per bin
    smooth_width = max(3, int(smooth_hz / freq_res))
    return uniform_filter1d(mag_db, size=smooth_width)


def detect_formant_peaks(smooth_spectrum: np.ndarray,
                          freqs: np.ndarray,
                          fs: int,
                          n_fft: int,
                          max_formants: int = 3
                          ) -> List[float]:
    """在平滑频谱包络上检测共振峰。

    改进的峰检测策略（全局搜索 + 排序）：
    1. 在 180-4000 Hz 范围内查找所有候选峰
    2. 使用 prominence 和 height 双重阈值
    3. 按 prominence × height 综合评分排序
    4. 取评分最高的若干个峰，按频率排序 → F1, F2, F3
    5. 验证并修正到合理范围
    6. 避免将基频谐波误判为共振峰（低频需要更高 prominence）

    Args:
        smooth_spectrum: 平滑后的对数频谱
        freqs: 频率轴 (Hz)
        fs: 采样率 (Hz)
        n_fft: FFT 点数
        max_formants: 共振峰数量

    Returns:
        [F1, F2, F3] Hz
    """
    freq_res = fs / n_fft
    baseline = np.median(smooth_spectrum)

    # 在 [180, 4000] Hz 范围查找所有候选峰
    f_low_total, f_high_total = 180.0, 4000.0
    mask = (freqs >= f_low_total) & (freqs <= f_high_total)
    f_roi = freqs[mask]
    s_roi = smooth_spectrum[mask]

    if len(s_roi) < 10:
        # 数据不足，返回默认值
        return [500.0, 1500.0, 2500.0]

    # 最小峰间距（避免检测到同一共振峰的旁瓣）
    distance = max(1, int(MIN_FORMANT_SEPARATION / freq_res))

    # 第一步：用适度阈值找峰
    peaks, properties = find_peaks(
        s_roi,
        prominence=3.0,
        height=baseline + 2.0,
        distance=distance,
    )

    if len(peaks) < max_formants:
        # 降低阈值重试
        peaks, properties = find_peaks(
            s_roi,
            prominence=1.0,
            height=baseline,
            distance=max(1, distance // 2),
        )

    if len(peaks) == 0:
        return [500.0, 1500.0, 2500.0]

    # 计算每个峰的评分 = prominence × (height - baseline)
    prominences = properties['prominences']
    heights = s_roi[peaks] - baseline

    # 加入频率位置惩罚：过低频率的峰很可能是 F0 谐波
    # 低于 350 Hz 的峰被大幅降权
    peak_freqs = f_roi[peaks]
    freq_penalty = np.ones(len(peaks))
    for i, pf in enumerate(peak_freqs):
        if pf < 350.0:
            freq_penalty[i] = 0.2  # 严重惩罚低频峰（可能是 F0 谐波）

    scores = prominences * heights * freq_penalty

    # 按评分降序排列
    sorted_indices = np.argsort(scores)[::-1]

    # 取评分最高的若干个峰
    num_to_take = min(max_formants + 2, len(sorted_indices))  # 多取几个备用
    best_indices = sorted_indices[:num_to_take]
    best_freqs = peak_freqs[best_indices]

    # 按频率升序排列
    best_freqs = np.sort(best_freqs)

    # 去除过近的峰（保留频率更低者 — 共振峰特征更明显）
    filtered = []
    for f in best_freqs:
        if not filtered or f - filtered[-1] > MIN_FORMANT_SEPARATION:
            filtered.append(f)
        # 如果太近，跳过（保留前一个即频率更低者）

    # 确保至少取到 max_formants 个
    while len(filtered) < max_formants and len(best_freqs) > len(filtered):
        # 从剩余峰中补充
        remaining = [f for f in best_freqs if f not in filtered]
        if not remaining:
            break
        filtered.append(remaining[0])
        filtered.sort()

    # 取前 max_formants 个
    formants = filtered[:max_formants]
    while len(formants) < max_formants:
        formants.append(500.0 + len(formants) * 1000.0)
    formants.sort()

    # 验证和修正
    ranges = [
        FORMANT_RANGES['F1'],
        FORMANT_RANGES['F2'],
        FORMANT_RANGES['F3'],
    ]

    # 尝试将检测到的峰分配到最接近的范围
    assigned = []
    for f in formants[:max_formants]:
        # 找到最接近这个频率的范围
        best_range_idx = 0
        best_dist = float('inf')
        for i, (r_low, r_high) in enumerate(ranges):
            mid = (r_low + r_high) / 2.0
            dist = abs(f - mid)
            if dist < best_dist and i not in [a[0] for a in assigned]:
                best_dist = dist
                best_range_idx = i
        assigned.append((best_range_idx, f))

    # 按范围索引排序
    assigned.sort(key=lambda x: x[0])
    result = [f for _, f in assigned]

    # 确保 F1 < F2 < F3
    for i in range(1, len(result)):
        if result[i] <= result[i-1]:
            result[i] = result[i-1] + MIN_FORMANT_SEPARATION

    # 裁剪到合理范围
    for i in range(min(len(result), len(ranges))):
        result[i] = np.clip(result[i], ranges[i][0], ranges[i][1])

    while len(result) < max_formants:
        result.append(ranges[len(result)][0] + 200.0)

    return result[:max_formants]


def estimate_formants_spectral(signal: np.ndarray, fs: int,
                                n_fft: int = 4096,
                                max_formants: int = 3,
                                use_cepstral: bool = True) -> List[float]:
    """通过频谱平滑 + 包络峰检测估计共振峰（主要方法）。

    算法步骤：
    1. 预加重：增强高频能量，补偿 -6dB/oct 衰减
    2. 加窗 + FFT → 对数幅度谱
    3. 倒谱平滑（或滑动平均）→ 去除谐波纹波，保留共振峰包络
    4. 在指定频率范围内检测局部极大值 → 共振峰

    为什么倒谱法更有效？
    - 语音信号 = 声源 * 声道（时域卷积）
    - log|FFT| 将卷积变为加法
    - IFFT(log|FFT|) = 倒谱，声源和声道在不同倒谱频率区域
    - 低通 lifter 分离声道响应 → 平滑包络
    - 相比滑动平均，倒谱法更好地保留了共振峰形状

    这体现了"包络"概念：
    频谱 = 谐波细结构（快变化）× 共振峰包络（慢变化）
    平滑 = 低通滤波 → 提取慢变化分量 = 共振峰包络

    Args:
        signal: 输入信号
        fs: 采样率 (Hz)
        n_fft: FFT 点数
        max_formants: 返回的共振峰数
        use_cepstral: 是否使用倒谱平滑（默认 True）

    Returns:
        [F1, F2, F3] Hz
    """
    # 步骤 1: 预加重
    preemph = np.zeros_like(signal)
    preemph[0] = signal[0]
    preemph[1:] = signal[1:] - 0.97 * signal[:-1]

    # 步骤 2: 加窗 FFT
    window = np.hamming(len(preemph))
    mag = np.abs(np.fft.rfft(preemph * window, n=n_fft))
    mag_db = 20.0 * np.log10(np.maximum(mag, 1e-12))
    freqs = np.fft.rfftfreq(n_fft, d=1/fs)

    # 步骤 3: 频谱包络估计
    if use_cepstral:
        # 先用滑动平均做初始平滑（去除最细的谐波结构）
        freq_res = fs / n_fft
        ma_width = max(3, int(80.0 / freq_res))
        pre_smooth = uniform_filter1d(mag_db, size=ma_width)
        # 再用倒谱法提取包络
        spectrum_smooth = estimate_spectral_envelope_cepstral(
            pre_smooth, freqs, fs, n_fft, lifter_cutoff_ms=2.5)
    else:
        spectrum_smooth = estimate_spectral_envelope_ma(
            mag_db, freqs, fs, n_fft, smooth_hz=150.0)

    # 步骤 4: 在受限频率范围检测共振峰
    formants = detect_formant_peaks(
        spectrum_smooth, freqs, fs, n_fft, max_formants)

    return formants


def estimate_formants_lpc(signal: np.ndarray, fs: int,
                           order: int = 14,
                           max_formants: int = 3) -> List[float]:
    """LPC 极点分析法估计共振峰（备选方法）。

    适合周期性强、信噪比高的信号。

    声道可建模为全极点滤波器：
    H(z) = G / (1 - Σ a_k * z^{-k})

    共振峰对应 H(z) 的极点频率。

    Args:
        signal: 输入信号
        fs: 采样率
        order: LPC 阶数（通常为 2 * 预期共振峰数 + 2）
        max_formants: 返回的共振峰数

    Returns:
        [F1, F2, F3] Hz
    """
    from scipy.linalg import solve_toeplitz

    n = len(signal)
    preemph = np.zeros(n)
    preemph[0] = signal[0]
    preemph[1:] = signal[1:] - 0.97 * signal[:-1]

    # 自相关
    r = np.zeros(order + 1)
    for k in range(order + 1):
        r[k] = np.dot(preemph[:n-k], preemph[k:])

    if r[0] < 1e-10:
        return [0.0] * max_formants

    try:
        lpc = -solve_toeplitz(r[:-1], r[1:])
    except Exception:
        return [0.0] * max_formants

    # 极点分析
    denom = np.ones(order + 1)
    denom[1:] = -lpc
    try:
        roots = np.roots(denom)
    except Exception:
        return [0.0] * max_formants

    candidates = []
    for root in roots:
        r_mag = np.abs(root)
        angle = np.abs(np.angle(root))
        freq = angle * fs / (2.0 * np.pi)
        bw = -np.log(max(r_mag, 1e-12)) * fs / np.pi
        # 极点筛选：幅度足够大，频率在合理范围，带宽合理
        if r_mag > 0.7 and 80 < freq < 4200 and 20 < bw < 600:
            candidates.append((freq, bw, r_mag))

    if len(candidates) == 0:
        return [0.0] * max_formants

    # 按频率排序
    candidates.sort(key=lambda x: x[0])

    # 合并在 150 Hz 以内的极点（取幅度最大的）
    merged = []
    for c in candidates:
        if not merged:
            merged.append(c)
        elif c[0] - merged[-1][0] > 150.0:
            merged.append(c)
        elif c[2] > merged[-1][2]:
            merged[-1] = c

    # 使用共振峰范围约束分配 F1, F2, F3
    ranges = [
        FORMANT_RANGES['F1'],
        FORMANT_RANGES['F2'],
        FORMANT_RANGES['F3'],
    ]

    formants = []
    for f_low, f_high in ranges[:max_formants]:
        best_freq = (f_low + f_high) / 2.0  # 默认中点
        best_mag = 0.0
        for freq, bw, mag in merged:
            if f_low <= freq <= f_high and mag > best_mag:
                best_mag = mag
                best_freq = freq
        formants.append(best_freq)

    return formants


def extract_formants(signal: np.ndarray, fs: int,
                      method: str = 'spectral') -> List[float]:
    """提取共振峰特征 [F1, F2, F3]。

    策略：
    1. 默认使用改进的频谱法（倒谱平滑 + 范围约束）
    2. 如果检测到的共振峰异常（在边界值上），尝试 LPC
    3. LPC 失败则回退到频谱法

    Args:
        signal: 输入信号
        fs: 采样率 (Hz)
        method: 'spectral'（频谱平滑，推荐）或 'lpc'

    Returns:
        [F1, F2, F3] Hz
    """
    if method == 'lpc':
        formants = estimate_formants_lpc(signal, fs)
        valid = sum(1 for f in formants if f > 10.0)
        if valid >= 2:
            return [round(f, 2) for f in formants]

    # 默认使用改进的频谱平滑法
    formants = estimate_formants_spectral(signal, fs, use_cepstral=True)

    # 验证：如果结果看起来不合理（都落在边界上），尝试 LPC
    ranges = [
        FORMANT_RANGES['F1'],
        FORMANT_RANGES['F2'],
        FORMANT_RANGES['F3'],
    ]
    at_boundary = 0
    for i, (f_low, f_high) in enumerate(ranges[:3]):
        if abs(formants[i] - f_low) < 5.0 or abs(formants[i] - f_high) < 5.0:
            at_boundary += 1

    if at_boundary >= 2:
        # 频谱法效果不好，尝试 LPC
        lpc_formants = estimate_formants_lpc(signal, fs)
        lpc_valid = sum(1 for f in lpc_formants if f > 10.0)
        if lpc_valid >= 2:
            formants = lpc_formants

    return [round(f, 2) for f in formants]


def validate_formants(formants: List[float]) -> List[float]:
    """验证和修正共振峰估计值。

    规则：
    1. F1 < F2 < F3
    2. F1 在 180-1100 Hz
    3. F2 在 600-3000 Hz
    4. F3 在 1800-4000 Hz
    5. F2 - F1 >= 100 Hz
    6. F3 - F2 >= 200 Hz

    Args:
        formants: [F1, F2, F3]

    Returns:
        修正后的 [F1, F2, F3]
    """
    ranges = [
        FORMANT_RANGES['F1'],
        FORMANT_RANGES['F2'],
        FORMANT_RANGES['F3'],
    ]

    result = list(formants)
    for i in range(3):
        f_low, f_high = ranges[i]
        if result[i] < f_low or result[i] > f_high:
            result[i] = (f_low + f_high) / 2.0

    # 确保 F1 < F2 < F3
    if result[1] <= result[0]:
        result[1] = result[0] + 200.0
    if result[2] <= result[1]:
        result[2] = result[1] + 500.0

    return result


def extract_features_for_all(all_signals: dict, fs: int,
                              method: str = 'spectral') -> list:
    """对所有信号提取共振峰特征。

    Args:
        all_signals: {vowel: [signal, ...]}
        fs: 采样率 (Hz)
        method: 提取方法

    Returns:
        特征记录列表
    """
    records = []
    for vowel, signals in all_signals.items():
        for idx, signal in enumerate(signals):
            f1, f2, f3 = extract_formants(signal, fs, method=method)
            f1, f2, f3 = validate_formants([f1, f2, f3])
            records.append({
                'vowel': vowel,
                'sample_id': idx + 1,
                'F1_Hz': round(f1, 2),
                'F2_Hz': round(f2, 2),
                'F3_Hz': round(f3, 2),
            })
    return records
