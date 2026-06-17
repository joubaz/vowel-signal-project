# 元音信号的合成和识别

信号与系统课程项目

## 项目概述

本项目使用 Python 实现了五个基础元音 (`/a/`, `/e/`, `/i/`, `/o/`, `/u/`) 的：

- **合成**：基于声源-滤波器模型的频域信号合成（FFT 频域相乘 + IFFT）
- **分析**：FFT 频谱分析、STFT 声谱图、倒谱法/LPC 共振峰提取
- **识别**：模板匹配（欧氏距离）和 KNN 分类器（k=5，70/30 训练/测试划分）
- **验证**：使用 Hillenbrand et al. (1995) 真实语音数据集（1390 个样本）进行对比

## 环境安装

```bash
cd vowel_signal_project
pip install -r requirements.txt
```

**依赖**：numpy, scipy, matplotlib, pandas, scikit-learn（Python >= 3.8）

## 运行

```bash
python main.py
```

程序自动完成：
1. 下载 Hillenbrand 1995 数据集（~21 MB，仅首次；若下载失败见常见问题）
2. 合成 5 类元音各 30 个样本（共 150 个 WAV 文件）
3. 提取共振峰特征（倒谱平滑法 + vowdata.dat 实测值）
4. 运行模板匹配和 KNN 分类（KNN 使用 70/30 训练/测试划分）
5. 生成所有可视化图表和课程报告素材

运行时间约 5–10 秒。

## 项目结构

```
vowel_signal_project/
├── README.md
├── requirements.txt
├── main.py                         # 主程序入口
├── src/
│   ├── __init__.py
│   ├── synthesize.py               # 元音合成（频域声源-滤波器模型）
│   ├── features.py                 # 特征提取（倒谱平滑 / LPC）
│   ├── recognize.py                # 识别分类（模板匹配 / KNN）
│   ├── visualize.py                # 可视化（波形/频谱/声谱/散点/混淆矩阵）
│   ├── utils.py                    # 工具函数
│   └── dataset.py                  # Hillenbrand 1995 数据集加载
├── data/
│   ├── h95-alldata.zip             # Hillenbrand 1995 数据集（自动下载）
│   ├── generated_wav/              # 合成 WAV 文件（150 个）
│   ├── features.csv                # 合成数据特征
│   └── features_real.csv           # 真实数据特征（来自 vowdata.dat）
├── results/
│   ├── waveform/                   # 时域波形图 (5 张)
│   ├── spectrum/                   # FFT 频谱图 (5 张)
│   ├── spectrogram/                # STFT 声谱图 (5 张)
│   ├── f1_f2_scatter.png           # F1-F2 散点图
│   ├── confusion_matrix_template.png
│   ├── confusion_matrix_knn.png
│   ├── recognition_result.csv
│   ├── recognition_result_real.csv
│   └── comparison/                 # 合成 vs 真实对比图
│       ├── f1_f2_synthetic.png
│       ├── f1_f2_real.png
│       ├── f1_f2_comparison.png
│       └── cm_*.png (4 张混淆矩阵)
└── report_material.md              # 课程报告素材
```

## 运行结果

### 识别准确率

KNN 使用 **70%/30% 分层抽样训练/测试划分**（random_state=42），仅在测试集上评估。
模板匹配在所有样本上评估（无需训练参数）。

| 数据源 | 方法 | 测试集 | 准确率 |
|--------|------|--------|--------|
| 合成数据 (n=150) | 模板匹配 | 全量 150 | ~64% |
| 合成数据 (n=150) | KNN (k=5) | 测试集 45 | ~89% |
| Hillenbrand 1995 (n=1390) | 模板匹配 | 全量 1355 | ~61% |
| Hillenbrand 1995 (n=1390) | KNN (k=5) | 测试集 407 | ~73% |

> **注意**：KNN 使用 70/30 训练/测试分层划分（random_state=42），仅在测试集
> 上评估准确率，确保了评估的公正性。合成数据 KNN 准确率高于真实数据，原因是
> 合成数据的共振峰固定，不同元音在 F1-F2 空间中形成良好分离的聚类；真实数据的
> 说话者差异导致分布重叠。

### 共振峰参考值

| 元音 | 合成设计 F1/F2 (Hz) | 真实数据 F1/F2 (Hz, 中位数) |
|------|---------------------|---------------------------|
| /a/  | 730 / 1090          | 743 / 1830                |
| /e/  | 530 / 1840          | 582 / 2199                |
| /i/  | 270 / 2290          | 442 / 2498                |
| /o/  | 570 / 840           | 636 / 1065                |
| /u/  | 300 / 870           | 490 / 1162                |

> 真实数据的 F2 普遍高于合成设计值，反映了真实语音中声道形状与简化模型之间的差异。

## 元音映射

12 个 Hillenbrand 原始元音标签映射到 5 类：

| 目标类别 | Hillenbrand 标签 | 示例词 | 说明 |
|----------|-----------------|--------|------|
| /a/ | ae, ah | had, hod/cot | 低元音 |
| /e/ | eh, ei | head, haid | 中前元音 |
| /i/ | iy, ih | heed, hid | 高前元音 |
| /o/ | oa, aw | boat, hawed | 中后元音 |
| /u/ | uw, oo | who'd, hood | 高后元音 |

跳过的标签：er (heard), uh (hud)

## 数据集来源

- **Hillenbrand 1995**: 自动从 GitHub 下载 `h95-alldata.zip`（约 21 MB）
- **URL**: https://github.com/santiagobarreda/hillenbrand_et_al_1995
- **内容**：men.zip（45 男）、women.zip（48 女）、kids.zip（46 儿童）
- **共振峰参考**：vowdata.dat（含 F1–F4 在稳态、20%、50%、80% 时间点的实测值）
- **每位说话者**：12 个元音 × 1 次发音 = 12 个 WAV 文件
- **总计**：139 × 12 = 1668 个 WAV，其中 1390 个映射到本项目 5 类

## 课程知识点对应关系

| 知识点 | 代码位置 | 说明 |
|--------|----------|------|
| 采样定理 | `synthesize.py` FS=16000 | fs/2=8000 Hz > 语音最高频率 4000 Hz |
| 傅里叶变换 (FFT) | `features.py` estimate_formants_spectral() | 时域→频域，频谱分析 |
| LTI 系统 | `synthesize.py` synthesize_vowel() | 声道 = LTI 滤波器，输入→系统→输出 |
| 卷积定理 | `synthesize.py` 频域相乘 | 时域卷积 ↔ 频域相乘 |
| STFT | `visualize.py` plot_spectrogram() | 加窗分帧，时间-频率分析 |
| 倒谱分析 | `features.py` estimate_spectral_envelope_cepstral() | 同态滤波，声源/声道分离 |
| LPC | `features.py` estimate_formants_lpc() | 全极点模型，声道建模 |
| 共振峰理论 | `features.py`, `recognize.py` | F1-F2 元音空间分类 |
| KNN 分类 | `recognize.py` classify_by_knn() | 训练/测试划分，非参数分类 |

## 参数说明

| 参数 | 文件 | 默认值 | 说明 |
|------|------|--------|------|
| FS | synthesize.py | 16000 Hz | 采样率 |
| DURATION | synthesize.py | 1.0 s | 样本时长 |
| N_PER_VOWEL | main.py | 30 | 每类合成样本数 |
| F0 范围 | utils.py | 100–180 Hz | 基频随机范围 |
| 共振峰设计值 | synthesize.py VOWEL_FORMANTS | 见表 | F1/F2/F3 合成参数 |
| 共振峰带宽 | synthesize.py | 60 Hz | 高斯共振峰 σ |
| 预加重系数 | features.py | 0.97 | 高频补偿 |
| Lifter 截止 | features.py | 2.5 ms | 倒谱平滑程度 |
| LPC 阶数 | features.py | 14 | 极点模型阶数 |
| KNN k | recognize.py | 5 | 近邻数 |
| 测试集比例 | recognize.py | 0.30 | 训练/测试划分 |
| Random seed | main.py / recognize.py | 42 | 可复现性 |

## 输出文件说明

### data/ 目录

| 文件 | 内容 | 格式 |
|------|------|------|
| `generated_wav/*.wav` | 150 个合成元音音频 | 16-bit PCM, 16000 Hz |
| `features.csv` | 合成数据共振峰（自动提取） | CSV |
| `features_real.csv` | 真实数据共振峰（vowdata.dat 实测） | CSV |

### results/ 目录

| 文件 | 内容 |
|------|------|
| `waveform/*.png` | 5 张时域波形图（前 50 ms） |
| `spectrum/*.png` | 5 张 FFT 频谱图（0–4000 Hz，标注共振峰） |
| `spectrogram/*.png` | 5 张 STFT 声谱图（时间-频率） |
| `f1_f2_scatter.png` | 合成数据 F1-F2 散点图 |
| `confusion_matrix_*.png` | 模板匹配和 KNN 的混淆矩阵 |
| `recognition_result*.csv` | 每个样本的分类结果 |
| `comparison/f1_f2_*.png` | 合成 vs 真实 F1-F2 对比图 |
| `comparison/cm_*.png` | 各方法的混淆矩阵 |

## 常见问题

### Q: 自动下载数据集失败怎么办？

数据集约 21 MB，从 GitHub 下载。如果网络受限：

1. 手动下载 `h95-alldata.zip`：
   https://github.com/santiagobarreda/hillenbrand_et_al_1995/raw/main/h95-alldata.zip
2. 将下载的文件放到 `vowel_signal_project/data/` 目录下
3. 重新运行 `python main.py`，程序会自动检测已有文件并跳过下载

### Q: 中文显示乱码？

项目的图像使用英文标注（DejaVu Sans 字体），不需要中文字体。终端中文输出乱码
不影响程序运行和图像生成。

### Q: pip install 失败？

```bash
# 使用国内镜像
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### Q: Python 版本要求？

Python >= 3.8，推荐 Python 3.10+。

### Q: 如何仅运行部分功能？

```python
# 仅合成
from src.synthesize import synthesize_all_vowels
signals = synthesize_all_vowels()

# 仅加载数据集
from src.dataset import load_dataset_safe
signals, ref, meta, templates = load_dataset_safe('data')
```

## 参考文献

1. Hillenbrand, J., Getty, L.A., Clark, M.J., & Wheeler, K. (1995).
   *Acoustic characteristics of American English vowels.*
   Journal of the Acoustical Society of America, 97(5), 3099–3111.

2. Peterson, G.E., & Barney, H.L. (1952). *Control methods used in a study
   of the vowels.* Journal of the Acoustical Society of America, 24(2), 175–184.

3. Oppenheim, A.V., & Schafer, R.W. (2010). *Discrete-Time Signal Processing*
   (3rd ed.). Prentice Hall.

4. 郑君里, 应启珩, 杨为理. (2011). 《信号与系统》（第三版）. 高等教育出版社.

5. Dataset repository:
   https://github.com/santiagobarreda/hillenbrand_et_al_1995

## 许可

本项目仅供课程学习和教学使用。Hillenbrand 1995 数据集的版权归原作者所有。
