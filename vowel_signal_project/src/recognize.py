"""
元音识别模块

本模块实现基于共振峰特征的元音分类识别。

涉及的信号与系统知识点：
1. 特征空间与距离度量：将共振峰频率（F1, F2）视为二维特征空间中的点，
   不同元音在该空间中形成不同的聚类。欧氏距离是特征空间中
   最直观的相似度度量。

2. 模板匹配：利用各元音的参考共振峰值作为模板，计算待识别样本
   与各模板的欧氏距离，选择距离最小的模板作为识别结果。

3. KNN 分类器：基于 k 个最近邻样本投票的分类方法，是非参数分类器。
   使用训练集/测试集划分确保评估的公正性。

4. 混淆矩阵：评估分类器性能的标准工具，展示了各类别的正确分类
   和错误分类情况，直观反映不同元音之间的混淆模式。
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
from sklearn.model_selection import train_test_split

# 元音共振峰参考模板值
# 这些值作为"理想"的共振峰位置，用于基于模板距离的分类方法
FORMANT_TEMPLATES: Dict[str, Tuple[float, float]] = {
    'a': (730.0, 1090.0),
    'e': (530.0, 1840.0),
    'i': (270.0, 2290.0),
    'o': (570.0, 840.0),
    'u': (300.0, 870.0),
}


def euclidean_distance(f1: float, f2: float,
                       t_f1: float, t_f2: float) -> float:
    """计算样本特征与模板之间的欧氏距离。

    欧氏距离公式：
    d = sqrt((F1 - F1_template)² + (F2 - F2_template)²)

    在特征空间中，距离越小表示样本越接近该模板。
    从信号与系统的角度看，这是将高维频谱信息压缩到二维
    共振峰空间后进行的分类——是最简洁的特征表示形式。

    Args:
        f1: 样本的 F1 值 (Hz)
        f2: 样本的 F2 值 (Hz)
        t_f1: 模板的 F1 值 (Hz)
        t_f2: 模板的 F2 值 (Hz)

    Returns:
        欧氏距离
    """
    return np.sqrt((f1 - t_f1) ** 2 + (f2 - t_f2) ** 2)


def classify_by_template(f1: float, f2: float,
                         templates: Dict[str, Tuple[float, float]]
                         ) -> Tuple[str, float]:
    """使用最近邻模板匹配进行分类。

    算法：
    1. 计算样本 (F1, F2) 与所有元音模板的距离
    2. 选择距离最小的元音作为识别结果
    3. 返回识别标签和最小距离

    分类的物理意义：
    在声学空间中，F1 代表舌位的高低维度（开口度），
    F2 代表舌位的前后维度。不同元音在这两个维度上的
    组合是相对稳定和可区分的。

    最近邻分类器在特征空间中的决策边界是各模板点之间的
    垂直平分线（Voronoi 图）。这是一个简单而有效的
    非参数分类方法。

    Args:
        f1: 样本的 F1 值 (Hz)
        f2: 样本的 F2 值 (Hz)
        templates: 元音模板字典 {label: (F1, F2)}

    Returns:
        (predicted_label, min_distance)
    """
    min_dist = float('inf')
    best_vowel = '?'

    for vowel, (t_f1, t_f2) in templates.items():
        dist = euclidean_distance(f1, f2, t_f1, t_f2)
        if dist < min_dist:
            min_dist = dist
            best_vowel = vowel

    return best_vowel, min_dist


def classify_by_knn(features_df: pd.DataFrame,
                    k: int = 5,
                    test_size: float = 0.30,
                    random_state: int = 42
                    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, object]:
    """使用 KNN 分类器进行元音识别（使用训练集/测试集划分）。

    KNN（K-Nearest Neighbors）分类原理：
    1. 将数据集划分为训练集和测试集（stratified split）
    2. 在训练集上"学习"（KNN 仅存储训练样本，无显式训练过程）
    3. 对测试集中每个样本，在训练集中找 K 个最近邻
    4. 这 K 个样本的多数类别即为分类结果

    重要说明：
    - 本项目使用 70%/30% 训练/测试划分（分层抽样保证类别平衡）
    - KNN 在测试集上评估，确保评估的公正性

    Args:
        features_df: 包含特征的数据框，需有 'F1_Hz', 'F2_Hz', 'vowel' 列
        k: KNN 的近邻数，默认 5
        test_size: 测试集比例，默认 0.30
        random_state: 随机种子，确保可复现

    Returns:
        (X_train, X_test, y_train, y_test, y_pred, test_indices, model):
        - 训练/测试数据和标签
        - 测试集在原 DataFrame 中的索引
        - 训练好的模型
    """
    X = features_df[['F1_Hz', 'F2_Hz']].values
    y = features_df['vowel'].values

    # 分层抽样训练/测试划分（保留原始索引）
    n = len(features_df)
    indices = np.arange(n)
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, indices, test_size=test_size, random_state=random_state, stratify=y)

    model = KNeighborsClassifier(n_neighbors=k, metric='euclidean')
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    return X_train, X_test, y_train, y_test, y_pred, idx_test, model


def evaluate_classification(y_true: np.ndarray, y_pred: np.ndarray,
                            labels: List[str]) -> Dict:
    """评估分类结果并返回评估指标。

    评估指标包括：
    - 总体准确率：正确分类样本的比例
    - 每个类别的精确率、召回率、F1 分数
    - 混淆矩阵：展示各类别的分类详情

    混淆矩阵解读：
    - 对角线元素：正确分类的样本数
    - 非对角线元素：错误分类的样本数
    - 行：真实标签，列：预测标签
    - 混淆集中的元音对通常是在 F1-F2 空间中距离较近的元音

    Args:
        y_true: 真实标签数组
        y_pred: 预测标签数组
        labels: 元音标签列表

    Returns:
        包含评估指标的字典
    """
    accuracy = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    report = classification_report(y_true, y_pred, labels=labels,
                                   zero_division=0)

    return {
        'accuracy': accuracy,
        'confusion_matrix': cm,
        'classification_report': report,
        'labels': labels,
    }


def run_recognition(features_df: pd.DataFrame,
                    templates: Dict[str, Tuple[float, float]]
                    ) -> Tuple[pd.DataFrame, Dict, Dict]:
    """运行完整的元音识别流程。

    同时使用两种分类方法进行比较：
    1. 模板匹配（最近距离分类器）：基于理论共振峰值的简单分类
       对所有样本进行分类（无需训练/测试划分，因为没有学习过程）
    2. KNN 分类器：基于数据驱动的分类方法
       使用 70%/30% 训练/测试划分，仅在测试集上评估

    比较两种方法可以帮助理解：
    - 理论模板与实际数据的吻合程度
    - 数据驱动的分类方法是否优于固定模板

    Args:
        features_df: 特征数据框
        templates: 模板字典

    Returns:
        (result_df, template_eval, knn_eval)
        - result_df: 包含识别结果的数据框
        - template_eval: 模板匹配的评估结果
        - knn_eval: KNN 的评估结果
    """
    labels = sorted(templates.keys())

    # ---- 方法 1: 模板匹配 ----
    # 对所有样本进行模板匹配（无训练参数，可在全部数据上评估）
    template_preds = []
    template_dists = []
    for _, row in features_df.iterrows():
        pred, dist = classify_by_template(row['F1_Hz'], row['F2_Hz'], templates)
        template_preds.append(pred)
        template_dists.append(round(dist, 2))

    y_true = features_df['vowel'].values
    template_eval = evaluate_classification(
        y_true, np.array(template_preds), labels)

    # ---- 方法 2: KNN (使用训练/测试划分) ----
    X_train, X_test, y_train, y_test, y_pred_knn, idx_test, knn_model = classify_by_knn(
        features_df, k=5, test_size=0.30, random_state=42)

    knn_eval = evaluate_classification(y_test, y_pred_knn, labels)

    # ---- 构建结果表格 ----
    result_df = features_df.copy()
    result_df['predicted_template'] = template_preds
    result_df['template_distance'] = template_dists

    # KNN 预测：测试集有预测值，训练集标记为 'train'
    knn_pred_all = np.array(['train'] * len(features_df), dtype=object)
    for j, idx in enumerate(idx_test):
        knn_pred_all[idx] = y_pred_knn[j]

    result_df['predicted_knn'] = knn_pred_all
    result_df['correct_template'] = (result_df['vowel'] == result_df['predicted_template'])
    result_df['correct_knn'] = [
        None if p == 'train' else (result_df.iloc[i]['vowel'] == p)
        for i, p in enumerate(knn_pred_all)
    ]

    return result_df, template_eval, knn_eval


def print_evaluation(eval_result: Dict, method_name: str) -> None:
    """打印分类评估结果。

    Args:
        eval_result: evaluate_classification 返回的结果字典
        method_name: 分类方法名称（用于显示）
    """
    print(f"\n{'='*60}")
    print(f"  {method_name} 分类结果")
    print(f"{'='*60}")
    print(f"  总体准确率: {eval_result['accuracy']:.2%}")
    print(f"\n  分类报告:")
    for line in eval_result['classification_report'].split('\n'):
        print(f"  {line}")
    print(f"\n  混淆矩阵:")
    cm = eval_result['confusion_matrix']
    labels = eval_result['labels']
    header = " " * 8 + "".join(f"{l:>8s}" for l in labels)
    print(f"  {header}")
    for i, label in enumerate(labels):
        row = f"  {label:6s}" + "".join(f"{cm[i,j]:8d}" for j in range(len(labels)))
        print(row)
