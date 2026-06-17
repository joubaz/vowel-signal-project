"""
可视化模块

本模块生成项目所需的所有图像，包括：
- 时域波形图
- FFT 频谱图
- 声谱图 / STFT
- F1-F2 特征散点图
- 混淆矩阵图

涉及的信号与系统知识点：
- 时域波形：展示信号幅度随时间的变化，是信号最直观的表示形式
- 频谱图 (FFT)：展示信号在频域的幅度分布，反映信号的频率结构
- 声谱图 (Spectrogram/STFT)：展示信号频率内容随时间的三维变化
  横轴：时间，纵轴：频率，颜色：幅度
- STFT 的时间-频率折衷：窗长越大，频率分辨率越高但时间分辨率越低
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')  # 非交互式后端，适合后台生成图像文件
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import pandas as pd
from typing import Dict, List, Optional
import os


# ============================================================
# 全局绘图参数
# ============================================================
# 设置中文字体支持（如果系统有中文字体）
plt.rcParams['font.size'] = 11
plt.rcParams['axes.titlesize'] = 13
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 150
plt.rcParams['savefig.bbox'] = 'tight'

# Use fonts available on all systems
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']

# 元音对应的颜色映射
VOWEL_COLORS: Dict[str, str] = {
    'a': '#E74C3C',  # 红色
    'e': '#2ECC71',  # 绿色
    'i': '#3498DB',  # 蓝色
    'o': '#F39C12',  # 橙色
    'u': '#9B59B6',  # 紫色
}


def plot_waveform(signal: np.ndarray, fs: int, vowel: str,
                  save_path: str, show: bool = False) -> None:
    """绘制元音信号的时域波形图。

    时域波形展示了信号幅度（振幅）随时间的变化关系。
    横轴表示时间（秒），纵轴表示归一化幅度。

    从信号与系统的角度看：
    - 时域波形是信号最原始、最完整的表示
    - 对于周期性信号（如元音），波形呈现准周期特征
    - 波形的周期 = 1/F0（基频的倒数）

    解读要点：
    - 元音信号呈现明显的准周期性（与声带振动的基频相关）
    - 波形的包络反映了共振峰结构——不同元音的波形包络不同
    - 噪声成分使波形不完全周期性，更接近真实语音

    Args:
        signal: 输入信号数组
        fs: 采样率 (Hz)
        vowel: 元音标签
        save_path: 图像保存路径
        show: 是否显示图像（默认 False）
    """
    t = np.arange(len(signal)) / fs
    # 只绘制前 0.05 秒（50ms），以便看清波形细节
    samples_to_plot = min(int(0.05 * fs), len(signal))

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t[:samples_to_plot], signal[:samples_to_plot],
            color=VOWEL_COLORS.get(vowel, '#333333'), linewidth=0.8)
    ax.set_xlabel('Time / s')
    ax.set_ylabel('Amplitude')
    ax.set_title(f'Waveform of Vowel /{vowel}/ (first 50 ms)')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, samples_to_plot / fs)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path)
    if show:
        plt.show()
    plt.close(fig)


def plot_spectrum(signal: np.ndarray, fs: int, vowel: str,
                  save_path: str, n_fft: int = 4096, show: bool = False) -> None:
    """绘制元音信号的 FFT 幅度频谱图。

    频谱图通过傅里叶变换将信号从时域转换到频域，展示信号中
    各频率分量的幅度分布。

    傅里叶变换原理（信号与系统核心）：
    - 离散傅里叶变换（DFT）：X[k] = Σ x[n]·exp(-j2πkn/N)
    - FFT 是 DFT 的快速算法实现
    - 幅度谱 |X[k]| 表示频率分量 k·fs/N 的能量大小
    - 相位谱 arg(X[k]) 表示各频率分量的相位信息

    解读要点：
    - 峰值位置对应共振峰频率 (F1, F2, F3)
    - 不同元音的共振峰频率不同，在频谱上清晰可辨
    - 基频 (F0) 表现为低频端的一系列等间距谐波线
    - 共振峰对谐波进行"包络塑形"——谐波在共振峰处被放大

    Args:
        signal: 输入信号
        fs: 采样率 (Hz)
        vowel: 元音标签
        save_path: 保存路径
        n_fft: FFT 点数
        show: 是否显示
    """
    spectrum = np.abs(np.fft.rfft(signal, n=n_fft))
    freq = np.fft.rfftfreq(n_fft, d=1/fs)

    # 转换为 dB 刻度
    spectrum_db = 20 * np.log10(spectrum + 1e-12)
    # 只显示 0-4000 Hz 范围（语音共振峰的主要范围）
    mask = freq <= 4000

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(freq[mask], spectrum_db[mask],
            color=VOWEL_COLORS.get(vowel, '#333333'), linewidth=0.8)
    ax.set_xlabel('Frequency / Hz')
    ax.set_ylabel('Magnitude / dB')
    ax.set_title(f'FFT Spectrum of Vowel /{vowel}/')
    ax.grid(True, alpha=0.3)

    # 标注共振峰
    from .synthesize import VOWEL_FORMANTS
    if vowel in VOWEL_FORMANTS:
        for i, fc in enumerate(VOWEL_FORMANTS[vowel]):
            ax.axvline(x=fc, color='red', linestyle='--', alpha=0.5,
                       linewidth=1.0)
            ax.annotate(f'F{i+1}={fc} Hz', xy=(fc, -10), fontsize=9,
                        color='red', ha='center', va='bottom')

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path)
    if show:
        plt.show()
    plt.close(fig)


def plot_spectrogram(signal: np.ndarray, fs: int, vowel: str,
                     save_path: str, show: bool = False) -> None:
    """绘制元音信号的声谱图 (Spectrogram / STFT)。

    声谱图展示了信号的频率成分如何随时间变化，是短时傅里叶变换
    （STFT）的可视化表示。

    STFT 原理：
    1. 对信号加窗分帧
    2. 对每一帧计算 FFT
    3. 将各帧的幅度谱按时间排列
    → 得到时间-频率-幅度三维表示

    数学定义：
    X(t, ω) = Σ x[n]·w[n-t]·exp(-jωn)

    其中 w[n-t] 是窗函数，t 是时间索引，ω 是角频率。

    STFT 的时间-频率折衷（体现不确定性原理）：
    - 长窗 → 好频率分辨率，差时间分辨率
    - 短窗 → 好时间分辨率，差频率分辨率
    - 本项目使用 25ms 窗长，在两者间取得平衡

    解读要点：
    - 横轴：时间（秒），纵轴：频率（Hz）
    - 颜色深浅：能量大小（dB）
    - 水平条纹：共振峰（在不同时间保持稳定的频率带）
    - 垂直条纹：基频谐波（随时间均匀分布）
    - 元音信号在整个持续时间内频率结构稳定（稳态段）

    Args:
        signal: 输入信号
        fs: 采样率 (Hz)
        vowel: 元音标签
        save_path: 保存路径
        show: 是否显示
    """
    # 计算 STFT
    nperseg = int(0.025 * fs)  # 25ms 窗长
    noverlap = int(0.015 * fs)  # 15ms 重叠（帧移 = 10ms）
    nfft = 2048

    f, t_seg, Sxx = scipy_signal_for_stft(signal, fs, nperseg, noverlap, nfft)
    Sxx_db = 20 * np.log10(np.abs(Sxx) + 1e-12)

    fig, ax = plt.subplots(figsize=(10, 6))
    # 使用 pcolormesh 绘制声谱图
    pcm = ax.pcolormesh(t_seg, f, Sxx_db, shading='gouraud',
                        cmap='inferno', vmin=-80, vmax=0)
    ax.set_xlabel('Time / s')
    ax.set_ylabel('Frequency / Hz')
    ax.set_title(f'Spectrogram of Vowel /{vowel}/ (STFT)')
    ax.set_ylim(0, 4000)

    cbar = fig.colorbar(pcm, ax=ax, label='Magnitude / dB')
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path)
    if show:
        plt.show()
    plt.close(fig)


def scipy_signal_for_stft(signal, fs, nperseg, noverlap, nfft):
    """STFT 计算的辅助函数（封装导入依赖）。"""
    from scipy.signal import spectrogram
    f, t_seg, Sxx = spectrogram(signal, fs=fs, nperseg=nperseg,
                                noverlap=noverlap, nfft=nfft,
                                window='hamming')
    return f, t_seg, Sxx


def plot_f1_f2_scatter(features_df: pd.DataFrame,
                       templates: Optional[Dict[str, tuple]] = None,
                       save_path: str = "results/f1_f2_scatter.png",
                       show: bool = False) -> None:
    """绘制 F1-F2 特征分布散点图。

    在 F1-F2 平面（也称"元音空间"或"元音图"）中：
    - F1（第一共振峰）与舌位高低相关：F1 越高，舌位越低（开口越大）
    - F2（第二共振峰）与舌位前后相关：F2 越高，舌位越前
    - 将横轴设为 F2（但通常方向反转），纵轴设为 F1（方向反转），
      以模拟传统的元音四边形图（右下角为 /a/，左上角为 /i/）

    F1-F2 散点图的信号处理意义：
    1. 将高维频谱信息（全频带）压缩到二维共振峰空间
    2. 不同元音在 F1-F2 平面上形成可分离的聚类
    3. 验证了共振峰作为元音识别特征的有效性
    4. 散点的散布程度反映了基频变化和噪声对共振峰估计的影响

    Args:
        features_df: 包含 F1_Hz, F2_Hz, vowel 列的数据框
        templates: 可选的模板点字典
        save_path: 保存路径
        show: 是否显示
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    for vowel, color in VOWEL_COLORS.items():
        subset = features_df[features_df['vowel'] == vowel]
        ax.scatter(subset['F2_Hz'], subset['F1_Hz'],
                   c=color, label=f"/{vowel}/", alpha=0.7,
                   edgecolors='white', linewidth=0.5, s=60)

    # 绘制模板点（如果提供）
    if templates:
        for vowel, (f1, f2) in templates.items():
            ax.scatter(f2, f1, c='black', marker='X', s=200,
                       edgecolors='white', linewidth=1.0, zorder=10)
            ax.annotate(f"/{vowel}/ template", xy=(f2, f1),
                        xytext=(10, -10), textcoords='offset points',
                        fontsize=9, color='black')

    # 反转坐标轴以符合传统元音图习惯
    ax.invert_xaxis()
    ax.invert_yaxis()

    ax.set_xlabel('F2 / Hz (← front    back →)')
    ax.set_ylabel('F1 / Hz (← high    low →)')
    ax.set_title('F1-F2 Vowel Space (Formant Scatter Plot)')
    ax.legend(loc='upper right', title='Vowel Class')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path)
    if show:
        plt.show()
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, labels: List[str],
                          title: str, save_path: str,
                          show: bool = False) -> None:
    """绘制混淆矩阵热力图。

    混淆矩阵的解读：
    - 行（真实标签）→ 列（预测标签）
    - 对角线：正确分类数
    - 非对角线：错误分类数
    - 颜色深浅表示样本数量

    混淆矩阵是评估分类器性能的核心工具，可以：
    1. 直观看出哪些类别容易被混淆
    2. 识别系统性分类错误模式
    3. 计算精确率、召回率等衍指标

    例如：
    - 如果 /o/ 和 /u/ 混淆严重，说明它们在 F1-F2 空间中距离较近
    - 如果某元音被均匀分散到其他类别，说明其特征提取有问题

    Args:
        cm: 混淆矩阵 (n x n)
        labels: 类别标签列表
        title: 图表标题
        save_path: 保存路径
        show: 是否显示
    """
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, cmap='Blues', interpolation='nearest')

    # 在每个单元格中标注数值
    for i in range(len(labels)):
        for j in range(len(labels)):
            text_color = 'white' if cm[i, j] > cm.max() / 2 else 'black'
            ax.text(j, i, str(cm[i, j]),
                    ha='center', va='center',
                    color=text_color, fontsize=14, fontweight='bold')

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels([f'/{l}/' for l in labels])
    ax.set_yticklabels([f'/{l}/' for l in labels])
    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('True Label')
    ax.set_title(title)

    cbar = fig.colorbar(im, ax=ax, label='Count')
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path)
    if show:
        plt.show()
    plt.close(fig)


def generate_all_plots(all_signals: Dict[str, List[np.ndarray]],
                       fs: int,
                       features_df: pd.DataFrame,
                       template_eval: Dict,
                       knn_eval: Dict,
                       output_dir: str = "results") -> None:
    """生成所有可视化图像。

    为每个元音选取第一个样本作为代表性样本，生成：
    - waveform/
    - spectrum/
    - spectrogram/

    以及全局图像：
    - F1-F2 散点图
    - 混淆矩阵（模板匹配和 KNN 各一个）

    Args:
        all_signals: 所有合成信号字典
        fs: 采样率
        features_df: 特征数据框
        template_eval: 模板匹配评估结果
        knn_eval: KNN 评估结果
        output_dir: 输出目录
    """
    from .utils import ensure_dir

    waveform_dir = os.path.join(output_dir, 'waveform')
    spectrum_dir = os.path.join(output_dir, 'spectrum')
    spectrogram_dir = os.path.join(output_dir, 'spectrogram')

    for d in [waveform_dir, spectrum_dir, spectrogram_dir]:
        ensure_dir(d)

    print("\n生成可视化图像...")

    # 为每个元音生成时域、频域、时频图
    for vowel in all_signals:
        signal = all_signals[vowel][0]  # 取第一个样本作为代表

        plot_waveform(signal, fs, vowel,
                      os.path.join(waveform_dir, f'waveform_{vowel}.png'))
        print(f"  [OK] 波形图: /{vowel}/")

        plot_spectrum(signal, fs, vowel,
                      os.path.join(spectrum_dir, f'spectrum_{vowel}.png'))
        print(f"  [OK] 频谱图: /{vowel}/")

        plot_spectrogram(signal, fs, vowel,
                         os.path.join(spectrogram_dir, f'spectrogram_{vowel}.png'))
        print(f"  [OK] 声谱图: /{vowel}/")

    # F1-F2 散点图
    plot_f1_f2_scatter(
        features_df,
        templates=FORMANT_TEMPLATES_FOR_VIZ,
        save_path=os.path.join(output_dir, 'f1_f2_scatter.png'))
    print("  [OK] F1-F2 散点图")

    # 混淆矩阵 - 模板匹配
    plot_confusion_matrix(
        template_eval['confusion_matrix'],
        template_eval['labels'],
        'Confusion Matrix - Template Matching',
        os.path.join(output_dir, 'confusion_matrix_template.png'))
    print("  [OK] 混淆矩阵 (模板匹配)")

    # 混淆矩阵 - KNN
    plot_confusion_matrix(
        knn_eval['confusion_matrix'],
        knn_eval['labels'],
        'Confusion Matrix - KNN (k=5)',
        os.path.join(output_dir, 'confusion_matrix_knn.png'))
    print("  [OK] 混淆矩阵 (KNN)")

    print("所有图像生成完毕。\n")


# 与 recognize 模块共享模板（避免循环引用）
FORMANT_TEMPLATES_FOR_VIZ = {
    'a': (730.0, 1090.0),
    'e': (530.0, 1840.0),
    'i': (270.0, 2290.0),
    'o': (570.0, 840.0),
    'u': (300.0, 870.0),
}
