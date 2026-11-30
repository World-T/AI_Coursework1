#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

Task 6: Data Cleaning, Preprocessing and Feature Engineering
The workflow follows the requirements on page 10 of the coursework brief.
1. Explore class distributions and feature ranges.
2. Remove all-zero samples from failed MediaPipe detections.
3. Apply translation and scale normalisation:
      - Use the wrist (landmark 0) as the origin.
      - Scale by the Euclidean distance from the wrist to the middle-finger MCP joint (landmark 9).
4. Visualise the feature space using PCA.
5. Save the cleaned features to asl_features_cleaned.csv for Task 7.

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
        raise FileNotFoundError(f"Raw features not found: {filepath}. Run Task 5 (extract_features.py) first.")
    df = pd.read_csv(filepath)
    print(f"[+] Loaded raw data: {df.shape[0]} samples, {df.shape[1]} columns")
    return df


def perform_eda_and_plots(df):
    """
    1. Explore and visualise the data.
    """
    print("\n--- 1. Exploratory data analysis (EDA) ---")
    
    # 类别分布分析
    class_counts = df['label'].value_counts().sort_index()
    print("Class distribution:")
    print(class_counts.to_dict())

    # 特征取值范围分析 (Task 6: describing features range of values)
    coord_cols = [c for c in df.columns if c != 'label']
    non_zero_df = df[~(df[coord_cols] == 0.0).all(axis=1)]
    x_cols = [c for c in coord_cols if c.startswith('x_')]
    y_cols = [c for c in coord_cols if c.startswith('y_')]
    z_cols = [c for c in coord_cols if c.startswith('z_')]
    print("Raw feature ranges (excluding all-zero samples):")
    for axis_name, cols in [('X', x_cols), ('Y', y_cols), ('Z', z_cols)]:
        vals = non_zero_df[cols].values
        print(f"  {axis_name} axis: min {vals.min():.4f}, max {vals.max():.4f}, mean {vals.mean():.4f}, std {vals.std():.4f}")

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
    print("  [OK] Class distribution chart saved to eda_class_distribution.png")


def clean_noise(df):
    """
    2. Remove noise, duplicate features and geometric outliers.
    - Drop all-zero samples from failed MediaPipe detections.
    - Drop exact duplicate feature vectors.
    - Flag unusually small palm scales and normalised reach outside the 3×IQR bounds.
    """
    print("\n--- 2. Remove noise, duplicates and outliers ---")
    coord_cols = [c for c in df.columns if c != 'label']

    # 2.1 全 0 向量检测 (MediaPipe 漏检噪声)
    is_zero = (df[coord_cols] == 0.0).all(axis=1)
    noise_count = int(is_zero.sum())
    print(f"  [!] All-zero samples from failed detections: {noise_count}")
    if noise_count > 0:
        noise_labels = df.loc[is_zero, 'label'].value_counts().to_dict()
        print(f"  [!] All-zero samples by class: {noise_labels}")

    cleaned_df = df[~is_zero].copy().reset_index(drop=True)

    # 2.2 重复样本检测与剔除
    dup_mask = cleaned_df.duplicated(subset=coord_cols, keep='first')
    dup_count = int(dup_mask.sum())
    print(f"  [!] Duplicate feature vectors: {dup_count}")
    if dup_count > 0:
        dup_labels = cleaned_df.loc[dup_mask, 'label'].value_counts().to_dict()
        print(f"  [!] Duplicate samples by class: {dup_labels}")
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
    print(f"  [!] Geometric outlier check (3×IQR bounds [{lower_bound:.2f}, {upper_bound:.2f}], observed [{norm_reach.min():.2f}, {norm_reach.max():.2f}]): {outlier_count} found")
    if outlier_count > 0:
        cleaned_df = cleaned_df[~is_outlier].copy().reset_index(drop=True)

    print(f"  [[OK]] Samples retained after cleaning: {len(cleaned_df)} / {len(df)}")
    return cleaned_df


def normalize_hand_landmarks(df):
    """
    3. Normalise each hand for translation and scale.
    Each gesture has 21 landmarks (x0, y0, z0, ..., x20, y20, z20).
    - Centre the hand at the wrist (landmark 0) by subtracting its coordinates.
    - Scale by the distance from the wrist to the middle-finger MCP joint (landmark 9).
    """
    print("\n--- 3. Centre and scale the hand landmarks ---")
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

    print("  [[OK]] Normalisation complete. Each wrist is at the origin and the palm scale is normalised.")
    for axis_idx, axis_name in enumerate(['X', 'Y', 'Z']):
        axis_vals = norm_coords[:, :, axis_idx]
        print(f"    Normalised {axis_name} axis: min {axis_vals.min():.4f}, max {axis_vals.max():.4f}, mean {axis_vals.mean():.4f}, std {axis_vals.std():.4f}")
    return norm_df


def perform_feature_engineering_and_pca(norm_df):
    """
    4. Apply PCA and visualise the feature space.
    """
    print("\n--- 4. Principal component analysis (PCA) ---")
    coord_cols = [c for c in norm_df.columns if c != 'label']
    X = norm_df[coord_cols].values
    y = norm_df['label'].values

    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)
    explained_variance = pca.explained_variance_ratio_
    print(f"  [+] Explained variance of the first two components: PC1={explained_variance[0]:.2%}, PC2={explained_variance[1]:.2%}")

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
    print("  [[OK]] PCA scatter plot saved to pca_asl_clusters.png")


def run_pipeline():
    print("=" * 60)
    print(">>> Task 6: Data cleaning, preprocessing and feature engineering")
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
    print(f"[[OK]] Task 6 complete. Cleaned and normalised features saved to: {os.path.abspath(OUTPUT_CLEANED_CSV)}")
    print(f"    Valid samples: {len(normalized_df)} (63 normalised landmark features and one class label)")
    print("=" * 60)


if __name__ == "__main__":
    run_pipeline()
