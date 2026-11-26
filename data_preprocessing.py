#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

Task 6: Data Cleaning, Preprocessing and Feature Engineering
按照课程作业规范 Page 10 要求：
1. 探索性数据分析 (EDA): 分析类别分布与特征取值范围
2. 识别与剔除噪声: 过滤 MediaPipe 提取失败的全 0 样本
3. 几何不变性变换 (关键要点):
   - 平移不变性 (Translation Invariance): 以手腕关节 Landmark 0 为坐标原点归一化
   - 尺度不变性 (Scale Invariance): 以手腕到中指掌指关节 (MCP 9) 的欧氏距离为基准进行缩放归一化，消除距离相机的远近影响
4. 特征工程与降维可视化: PCA 聚类降维可视化，导出特征相关性
5. 保存清洗后的高质量特征矩阵 asl_features_cleaned.csv 供 Task 7 模型训练

@author: Group C01 (100564842, 100567845, 100567853, and 100565862)
@date:   21/10/2026
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# 防止 Windows 控制台输出 Unicode 字符时抛出 GBK 编码异常
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

# 设置 matplotlib 绘图风格
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

INPUT_CSV = "asl_features.csv"
OUTPUT_CLEANED_CSV = "asl_features_cleaned.csv"
FIGURES_DIR = "figures"
os.makedirs(FIGURES_DIR, exist_ok=True)


def load_raw_data(filepath=INPUT_CSV):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"找不到原始特征文件: {filepath}，请先运行 Task 5 (extract_features.py)")
    df = pd.read_csv(filepath)
    print(f"[+] 成功读取原始数据: {df.shape[0]} 样本, {df.shape[1]} 列")
    return df


def perform_eda_and_plots(df):
    """
    1. 探索性数据分析 (EDA) 与可视化输出
    """
    print("\n--- 1. 执行探索性数据分析 (EDA) ---")
    
    # 类别分布分析
    class_counts = df['label'].value_counts().sort_index()
    print("类别分布统计:")
    print(class_counts.to_dict())

    # 特征取值范围分析 (Task 6: describing features range of values)
    coord_cols = [c for c in df.columns if c != 'label']
    non_zero_df = df[~(df[coord_cols] == 0.0).all(axis=1)]
    x_cols = [c for c in coord_cols if c.startswith('x_')]
    y_cols = [c for c in coord_cols if c.startswith('y_')]
    z_cols = [c for c in coord_cols if c.startswith('z_')]
    print("原始有效特征取值范围 (Non-zero raw landmarks):")
    for axis_name, cols in [('X', x_cols), ('Y', y_cols), ('Z', z_cols)]:
        vals = non_zero_df[cols].values
        print(f"  {axis_name} 轴 -> min: {vals.min():.4f}, max: {vals.max():.4f}, mean: {vals.mean():.4f}, std: {vals.std():.4f}")

    # 绘制类别分布直方图
    plt.figure(figsize=(12, 5))
    bars = plt.bar(class_counts.index, class_counts.values, color='#4A90E2', edgecolor='#1F4E79', alpha=0.85)
    plt.axhline(class_counts.mean(), color='red', linestyle='--', linewidth=1.5, label=f'Mean Count ({class_counts.mean():.1f})')
    plt.title("ASL Dataset Class Distribution (Samples per Letter)", fontsize=14, fontweight='bold')
    plt.xlabel("ASL Letter", fontsize=12)
    plt.ylabel("Number of Samples", fontsize=12)
    plt.ylim(0, max(class_counts.values) + 10)
    plt.legend()
    plt.grid(axis='y', linestyle=':', alpha=0.6)
    
    # 标柱状图数值
    for bar in bars:
        h = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2., h + 0.5, f'{int(h)}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "eda_class_distribution.png"), dpi=200)
    plt.close()
    print("  [OK] 类别分布柱状图已保存: eda_class_distribution.png")


def clean_noise(df):
    """
    2. 噪声、重复值与离群值清洗 (Task 6: noise, duplicates and outliers)
    - 剔除 MediaPipe 未检出骨骼的全 0 噪声样本
    - 剔除完全重复的特征样本
    - 基于手部几何尺度 (palm_scale 与归一化最大指展距离 3×IQR) 检测异常离群样本
    """
    print("\n--- 2. 噪声、重复值与离群值清洗 ---")
    coord_cols = [c for c in df.columns if c != 'label']

    # 2.1 全 0 向量检测 (MediaPipe 漏检噪声)
    is_zero = (df[coord_cols] == 0.0).all(axis=1)
    noise_count = int(is_zero.sum())
    print(f"  [!] 检出 MediaPipe 未识别的全 0 噪声样本: {noise_count} 个")
    if noise_count > 0:
        noise_labels = df.loc[is_zero, 'label'].value_counts().to_dict()
        print(f"  [!] 全 0 噪声样本分布: {noise_labels}")

    cleaned_df = df[~is_zero].copy().reset_index(drop=True)

    # 2.2 重复样本检测与剔除
    dup_mask = cleaned_df.duplicated(subset=coord_cols, keep='first')
    dup_count = int(dup_mask.sum())
    print(f"  [!] 检出重复特征样本: {dup_count} 个")
    if dup_count > 0:
        dup_labels = cleaned_df.loc[dup_mask, 'label'].value_counts().to_dict()
        print(f"  [!] 重复样本分布: {dup_labels}")
        cleaned_df = cleaned_df[~dup_mask].copy().reset_index(drop=True)

    # 2.3 几何离群值检测 (手掌基准长度过小或归一化后最大指展超出 3×IQR)
    coords = cleaned_df[coord_cols].values.reshape(-1, 21, 3)
    shifted = coords - coords[:, 0:1, :]
    palm_scales = np.linalg.norm(shifted[:, 9, :], axis=1)
    safe_scales = np.where(palm_scales > 1e-6, palm_scales, 1.0)
    norm_reach = np.max(np.linalg.norm(shifted / safe_scales[:, None, None], axis=2), axis=1)

    q1, q3 = np.percentile(norm_reach, [25, 75])
    iqr = q3 - q1
    lower_bound = q1 - 3.0 * iqr
    upper_bound = q3 + 3.0 * iqr
    is_outlier = (palm_scales < 0.02) | (norm_reach < lower_bound) | (norm_reach > upper_bound)
    outlier_count = int(is_outlier.sum())
    print(f"  [!] 几何离群值检测 (3×IQR 范围 [{lower_bound:.2f}, {upper_bound:.2f}], 实测 [{norm_reach.min():.2f}, {norm_reach.max():.2f}]): 检出 {outlier_count} 个")
    if outlier_count > 0:
        cleaned_df = cleaned_df[~is_outlier].copy().reset_index(drop=True)

    print(f"  [[OK]] 清洗完成后剩余有效样本: {len(cleaned_df)} / {len(df)}")
    return cleaned_df


def normalize_hand_landmarks(df):
    """
    3. 关键几何变换: 平移不变性 + 尺度不变性归一化 (规范 Page 10 核心要求)
    每个手势包含 21 个骨骼点 (x0, y0, z0, ..., x20, y20, z20)
    - 平移不变性: 令手腕 Landmark 0 为坐标原点 (x_i - x_0, y_i - y_0, z_i - z_0)
    - 尺度不变性: 除以手腕 (0) 到中指根部 MCP (9) 的掌骨参考距离 (或手掌包围盒对角线)
    """
    print("\n--- 3. 几何不变性变换 (平移中心化 + 尺度自适应归一化) ---")
    coord_cols = [c for c in df.columns if c != 'label']
    coords = df[coord_cols].values.reshape(-1, 21, 3)  # shape: (N, 21, 3)

    norm_coords = np.zeros_like(coords)

    for i in range(len(coords)):
        hand = coords[i]  # (21, 3)
        wrist = hand[0]   # Landmark 0

        # 平移不变性: 以手腕为原点
        shifted = hand - wrist

        # 尺度不变性: 计算中指掌指关节 (MCP 9) 到手腕 (0) 的距离作为基准尺度
        palm_scale = np.linalg.norm(shifted[9])
        if palm_scale < 1e-6:
            # 防御性备用: 使用全体点与手腕的最大欧氏距离
            palm_scale = np.max(np.linalg.norm(shifted, axis=1))
            if palm_scale < 1e-6:
                palm_scale = 1.0

        scaled = shifted / palm_scale
        norm_coords[i] = scaled

    # 展开回平铺特征矩阵
    norm_flat = norm_coords.reshape(-1, 63)
    norm_df = pd.DataFrame(norm_flat, columns=coord_cols)
    norm_df['label'] = df['label'].values

    print("  [[OK]] 平移与尺度归一化完成: 所有样本手腕坐标归零 (0, 0, 0)，手掌主干尺寸归一化至单位标准向量。")
    for axis_idx, axis_name in enumerate(['X', 'Y', 'Z']):
        axis_vals = norm_coords[:, :, axis_idx]
        print(f"    归一化后 {axis_name} 轴 -> min: {axis_vals.min():.4f}, max: {axis_vals.max():.4f}, mean: {axis_vals.mean():.4f}, std: {axis_vals.std():.4f}")
    return norm_df


def perform_feature_engineering_and_pca(norm_df):
    """
    4. 特征工程与 PCA 降维可视化
    """
    print("\n--- 4. PCA 主成分分析与降维空间映射 ---")
    coord_cols = [c for c in norm_df.columns if c != 'label']
    X = norm_df[coord_cols].values
    y = norm_df['label'].values

    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)
    explained_variance = pca.explained_variance_ratio_
    print(f"  [+] PCA 前两个主成分方差解释率: PC1={explained_variance[0]:.2%}, PC2={explained_variance[1]:.2%}")

    # 绘制 2D PCA 聚类散点图
    plt.figure(figsize=(11, 8))
    unique_labels = sorted(list(set(y)))
    colors = plt.cm.tab20(np.linspace(0, 1, len(unique_labels)))

    for idx, letter in enumerate(unique_labels):
        mask = (y == letter)
        plt.scatter(X_pca[mask, 0], X_pca[mask, 1], label=letter, color=colors[idx], alpha=0.75, s=35)

    plt.title(f"ASL Hand Gestures 2D PCA Projection (Explained Variance: {sum(explained_variance):.1%})", fontsize=13, fontweight='bold')
    plt.xlabel(f"Principal Component 1 ({explained_variance[0]:.1%})", fontsize=11)
    plt.ylabel(f"Principal Component 2 ({explained_variance[1]:.1%})", fontsize=11)
    plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', ncol=2, fontsize=9)
    plt.grid(True, linestyle=':', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "pca_asl_clusters.png"), dpi=200)
    plt.close()
    print("  [[OK]] PCA 聚类分布散点图已保存: pca_asl_clusters.png")


def run_pipeline():
    print("=" * 60)
    print(">>> 启动 Task 6: 数据清洗、预处理与特征工程流水线")
    print("=" * 60)
    
    # 1. 载入原始数据并生成 EDA
    raw_df = load_raw_data(INPUT_CSV)
    perform_eda_and_plots(raw_df)

    # 2. 清洗全 0 噪声样本
    cleaned_df = clean_noise(raw_df)

    # 3. 几何不变性归一化 (Translation + Scale Invariance)
    normalized_df = normalize_hand_landmarks(cleaned_df)

    # 4. PCA 特征空间分析与可视化
    perform_feature_engineering_and_pca(normalized_df)

    # 5. 保存清洗预处理完毕的数据集
    normalized_df.to_csv(OUTPUT_CLEANED_CSV, index=False, encoding='utf-8')
    print("\n" + "=" * 60)
    print(f"[[OK]] Task 6 全部处理完成！清洗与归一化特征已保存至: {os.path.abspath(OUTPUT_CLEANED_CSV)}")
    print(f"    有效训练样本数: {len(normalized_df)} (63 维归一化骨骼特征 + 1 列类别标签)")
    print("=" * 60)


if __name__ == "__main__":
    run_pipeline()
