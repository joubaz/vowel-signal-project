"""
Hillenbrand et al. 1995 元音数据集模块

从 GitHub 下载、解压并解析 Hillenbrand 1995 元音数据集。

数据集信息：
- Hillenbrand, J., Getty, L.A., Clark, M.J., & Wheeler, K. (1995)
- 包含 45 位男声、48 位女声、46 位儿童的 12 个英语元音
- 采样率 16000 Hz，16-bit PCM WAV 格式
- vowdata.dat 包含共振峰测量值（F1-F4，在多个时间点）

元音标签映射（12 → 5 类）：
- /a/: ae (had), ah (hod/cot)         → 低元音
- /e/: eh (head), ei (haid)           → 中前元音
- /i/: iy (heed), ih (hid)            → 高前元音
- /o/: oa (boat), aw (hawed)          → 中后元音
- /u/: uw (who'd), oo (hood)          → 高后元音
（跳过的元音：er=heard, uh=hud）

文件命名规则：
- 字符 1: m=man, w=woman, b=boy, g=girl
- 字符 2-3: 说话人编号
- 字符 4-5: 元音代码
"""

import os
import sys
import zipfile
import urllib.request
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import scipy.io.wavfile as wavfile
from io import BytesIO

# ============================================================
# 元音标签映射
# ============================================================
# Hillenbrand 原始元音 → 5 类简化映射
VOWEL_MAP: Dict[str, str] = {
    'ae': 'a',   # had → /a/ (低前元音)
    'ah': 'a',   # hod/cot → /a/ (低后元音)
    'eh': 'e',   # head → /e/ (中前元音)
    'ei': 'e',   # haid → /e/ (中前元音，双元音近似)
    'iy': 'i',   # heed → /i/ (高前元音)
    'ih': 'i',   # hid → /i/ (高前元音，稍低)
    'oa': 'o',   # boat → /o/ (中后元音)
    'aw': 'o',   # hawed → /o/ (中后元音)
    'uw': 'u',   # who'd → /u/ (高后元音)
    'oo': 'u',   # hood → /u/ (高后元音，稍低)
}

# 我们关心的五类元音
TARGET_VOWELS: List[str] = ['a', 'e', 'i', 'o', 'u']

# 原始元音标签（在数据集中有效）
VALID_HILLENBRAND_LABELS: List[str] = list(VOWEL_MAP.keys())

# 扬声器类型映射
SPEAKER_TYPE: Dict[str, str] = {
    'm': 'man',
    'w': 'woman',
    'b': 'boy',
    'g': 'girl',
}

# 数据集 URL
DATASET_URL: str = (
    'https://github.com/santiagobarreda/hillenbrand_et_al_1995/raw/main/'
    'h95-alldata.zip'
)


def download_dataset(data_dir: str = "data") -> Optional[str]:
    """下载 Hillenbrand 1995 数据集（如果尚未下载）。

    如果下载失败，提供清晰的手动下载说明，程序可继续运行
    （仅合成数据部分）。

    Args:
        data_dir: 数据存储目录

    Returns:
        zip 文件路径，如果数据集不可用则返回 None
    """
    os.makedirs(data_dir, exist_ok=True)
    zip_path = os.path.join(data_dir, 'h95-alldata.zip')

    if not os.path.exists(zip_path):
        print(f"  正在下载 Hillenbrand 1995 数据集 (~21 MB)...")
        print(f"  URL: {DATASET_URL}")
        try:
            urllib.request.urlretrieve(DATASET_URL, zip_path)
            print(f"  下载完成: {os.path.getsize(zip_path) / 1024 / 1024:.1f} MB")
        except Exception as e:
            print(f"\n  {'='*50}")
            print(f"  [WARN] 自动下载失败: {e}")
            print(f"  {'='*50}")
            print(f"  请手动下载数据集：")
            print(f"    1. 浏览器打开: {DATASET_URL}")
            print(f"    2. 下载 h95-alldata.zip")
            print(f"    3. 将文件放到: {os.path.abspath(zip_path)}")
            print(f"    4. 重新运行 python main.py")
            print(f"  {'='*50}")
            if os.path.exists(zip_path):
                os.remove(zip_path)
            return None
    else:
        print(f"  数据集已存在: {zip_path}")

    return zip_path


def parse_filename(filename: str) -> Tuple[str, str, str, int]:
    """解析 Hillenbrand 文件名。

    文件名格式: <speaker_type><speaker_id><vowel_code>.wav
    例如: m01ae.wav → speaker_type='m', speaker_id='01', vowel_code='ae'

    Args:
        filename: WAV 文件名（不含路径）

    Returns:
        (speaker_type, speaker_id, vowel_code, speaker_number)
        例如: ('m', '01', 'ae', 1)
    """
    name = filename.replace('.wav', '')
    speaker_type = name[0]       # m, w, b, g
    speaker_id = name[1:3]       # 01-48
    vowel_code = name[3:5]       # ae, ah, aw, etc.
    speaker_number = int(speaker_id)
    return speaker_type, speaker_id, vowel_code, speaker_number


def load_wav_from_zip(zip_file: zipfile.ZipFile,
                      filename: str) -> Tuple[int, np.ndarray]:
    """从 zip 文件中读取 WAV 文件。

    Args:
        zip_file: 已打开的 ZipFile 对象
        filename: zip 内的文件名（如 'm01ae.wav'）

    Returns:
        (sample_rate, audio_data)
    """
    with zip_file.open(filename) as f:
        data = f.read()
    # 使用 BytesIO 从内存读取 WAV
    fs, signal = wavfile.read(BytesIO(data))
    # 转换为 float 归一化
    if signal.dtype == np.int16:
        signal = signal.astype(np.float64) / 32768.0
    elif signal.dtype == np.int32:
        signal = signal.astype(np.float64) / 2147483648.0
    return fs, signal


def parse_vowdata(vowdata_content: str) -> pd.DataFrame:
    """解析 vowdata.dat 共振峰测量数据。

    vowdata.dat 格式：
    - 头部有注释行（以非数字字符开头）
    - 数据行: filename dur_ms f0 F1_s F2_s F3_s F4_s
               F1_20 F2_20 F3_20 F1_50 F2_50 F3_50 F1_80 F2_80 F3_80

    我们使用稳态（steady state）的 F1, F2, F3 作为参考共振峰值。

    Args:
        vowdata_content: vowdata.dat 文件内容（字符串）

    Returns:
        DataFrame，包含 filename, duration_ms, f0, F1_steady, F2_steady,
        F3_steady, F4_steady 等列
    """
    lines = vowdata_content.strip().split('\n')
    data_lines = []

    for line in lines:
        line = line.strip()
        if not line:
            continue
        # 跳过注释/头部行
        parts = line.split()
        if len(parts) < 16:
            continue
        # 第一列应该是文件名（如 m01ae）
        if parts[0][0].isdigit():
            continue  # 跳过纯数字开头行
        if parts[0].startswith('('):
            continue  # 跳过版权行
        if parts[0].startswith('character'):
            continue  # 跳过格式说明
        if parts[0] in ['Filenames:', 'col1:', 'Note:', '  1']:
            continue  # 跳过头部
        if parts[0].startswith('col'):
            continue
        if parts[0] == 'characters':
            continue

        # 检查是否为有效数据行（第一个字段以 m/w/b/g 开头）
        if parts[0][0] in 'mwbg' and len(parts[0]) == 5:
            try:
                row = {
                    'filename': parts[0],
                    'duration_ms': float(parts[1]),
                    'f0': float(parts[2]),
                    'F1_steady': float(parts[3]),
                    'F2_steady': float(parts[4]),
                    'F3_steady': float(parts[5]),
                    'F4_steady': float(parts[6]),
                    'F1_20': float(parts[7]),
                    'F2_20': float(parts[8]),
                    'F3_20': float(parts[9]),
                    'F1_50': float(parts[10]),
                    'F2_50': float(parts[11]),
                    'F3_50': float(parts[12]),
                    'F1_80': float(parts[13]),
                    'F2_80': float(parts[14]),
                    'F3_80': float(parts[15]),
                }
                data_lines.append(row)
            except (ValueError, IndexError):
                continue

    return pd.DataFrame(data_lines)


def load_hillenbrand_dataset(data_dir: str = "data",
                              target_fs: int = 16000
                              ) -> Tuple[Dict[str, List[np.ndarray]],
                                         pd.DataFrame,
                                         pd.DataFrame]:
    """加载完整的 Hillenbrand 数据集。

    流程：
    1. 下载/定位 h95-alldata.zip
    2. 解析 vowdata.dat 获取共振峰参考值
    3. 从 men.zip, women.zip, kids.zip 读取 WAV 文件
    4. 按我们的 5 类元音标签组织数据
    5. 过滤无效数据

    Args:
        data_dir: 数据目录
        target_fs: 目标采样率（应匹配数据集原始采样率 16000 Hz）

    Returns:
        (all_signals, formant_ref_df, metadata_df)
        - all_signals: {vowel_label: [signal_array, ...]}
        - formant_ref_df: 共振峰参考值 DataFrame
        - metadata_df: 元数据（说话人信息等）
    """
    # 步骤 1: 获取数据集
    zip_path = download_dataset(data_dir)
    if zip_path is None:
        print("  跳过真实数据集加载，仅使用合成数据。")
        return ({v: [] for v in TARGET_VOWELS}, pd.DataFrame(), pd.DataFrame())

    print("  正在解析数据集...")

    with zipfile.ZipFile(zip_path, 'r') as outer_zip:
        # 步骤 2: 解析 vowdata.dat
        with outer_zip.open('vowdata.dat') as f:
            vowdata_content = f.read().decode('utf-8', errors='replace')
        formant_ref = parse_vowdata(vowdata_content)

        # 只保留我们关心的元音
        formant_ref['vowel_code'] = formant_ref['filename'].apply(
            lambda x: x[3:5] if len(x) >= 5 else '')
        formant_ref['vowel_mapped'] = formant_ref['vowel_code'].map(VOWEL_MAP)
        formant_ref = formant_ref.dropna(subset=['vowel_mapped'])

        # 步骤 3: 读取 WAV 文件
        all_signals: Dict[str, List[np.ndarray]] = {v: [] for v in TARGET_VOWELS}
        metadata_records = []

        for zip_name in ['men.zip', 'women.zip', 'kids.zip']:
            print(f"    读取 {zip_name}...")
            with outer_zip.open(zip_name) as f:
                inner_data = f.read()
            with zipfile.ZipFile(BytesIO(inner_data)) as inner_zip:
                for wav_name in inner_zip.namelist():
                    if not wav_name.endswith('.wav'):
                        continue

                    # 解析文件名
                    speaker_type, speaker_id, vowel_code, speaker_num = \
                        parse_filename(wav_name)

                    # 映射到五类元音
                    mapped_vowel = VOWEL_MAP.get(vowel_code)
                    if mapped_vowel is None:
                        continue

                    # 读取 WAV
                    try:
                        fs, signal = load_wav_from_zip(inner_zip, wav_name)
                    except Exception:
                        continue

                    if fs != target_fs:
                        print(f"      [WARN] {wav_name}: fs={fs}, expected {target_fs}")
                        continue

                    # 过滤静音/无效信号
                    if len(signal) < 100:
                        continue
                    if np.max(np.abs(signal)) < 1e-6:
                        continue

                    # 归一化
                    max_val = np.max(np.abs(signal))
                    if max_val > 0:
                        signal = signal / max_val * 0.95

                    all_signals[mapped_vowel].append(signal)

                    metadata_records.append({
                        'filename': wav_name,
                        'speaker_type': speaker_type,
                        'speaker_id': speaker_id,
                        'speaker_num': speaker_num,
                        'vowel_code': vowel_code,
                        'vowel_mapped': mapped_vowel,
                        'fs': fs,
                        'duration_s': len(signal) / fs,
                    })

    metadata_df = pd.DataFrame(metadata_records)
    formant_ref_df = formant_ref

    # 打印统计信息
    print(f"\n  数据集加载完成:")
    for v in TARGET_VOWELS:
        n = len(all_signals[v])
        print(f"    /{v}/: {n} samples")

    print(f"  共 {len(metadata_df)} 个有效样本")
    print(f"  共振峰参考数据: {len(formant_ref_df)} 条记录")

    return all_signals, formant_ref_df, metadata_df


def get_formant_reference_for_classification(
        formant_ref_df: pd.DataFrame) -> Dict[str, Tuple[float, float]]:
    """从真实数据中提取各元音的平均共振峰作为分类模板。

    使用 vowdata.dat 中的稳态 F1, F2 作为参考值。
    对每个映射后的元音类别计算中位数，作为该类的模板。

    Args:
        formant_ref_df: 共振峰参考数据（来自 parse_vowdata）

    Returns:
        {vowel_label: (F1_mean, F2_mean)}
    """
    templates = {}
    # 只使用非零的有效共振峰
    valid_ref = formant_ref_df[
        (formant_ref_df['F1_steady'] > 0) &
        (formant_ref_df['F2_steady'] > 0)
    ]

    for v in TARGET_VOWELS:
        subset = valid_ref[valid_ref['vowel_mapped'] == v]
        if len(subset) > 0:
            f1 = subset['F1_steady'].median()
            f2 = subset['F2_steady'].median()
            templates[v] = (round(f1, 1), round(f2, 1))
        else:
            templates[v] = (0.0, 0.0)

    return templates


def load_dataset_safe(data_dir: str = "data") -> Tuple[Dict, pd.DataFrame, pd.DataFrame, Dict]:
    """安全加载数据集，处理可能的错误。

    Returns:
        (signals, formant_ref, metadata, templates)
    """
    try:
        signals, formant_ref, metadata = load_hillenbrand_dataset(data_dir)
        templates = get_formant_reference_for_classification(formant_ref)
        print("\n  基于真实数据的共振峰模板:")
        for v in TARGET_VOWELS:
            f1, f2 = templates[v]
            print(f"    /{v}/: F1={f1:.0f} Hz, F2={f2:.0f} Hz")
        return signals, formant_ref, metadata, templates
    except Exception as e:
        print(f"\n  警告: 无法加载 Hillenbrand 数据集: {e}")
        print(f"  将仅使用合成数据进行演示。")
        return {}, pd.DataFrame(), pd.DataFrame(), {}
