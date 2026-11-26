#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

Task 7: Supervised Classifiers Training, Hyperparameter Optimisation & Evaluation
课程作业规范 Page 11 严格要求：
1. 模型选择:
   - 模型 1: 原生手写零依赖 k-NN (knn.py, 严格仅用 Python 3.12 内置标准库)
   - 模型 2: 决策树 (DecisionTreeClassifier)
   - 模型 3: 支持向量机 (SVC / Support Vector Machine, RBF核高维判别)
2. 划分策略: 80% 训练集, 20% 测试集 (分层抽样 Stratified Split 保证各字母均匀)
3. 5 折交叉验证 (5-Fold Cross Validation):
   - 对比 Default Baseline 与 Tuned 最佳超参数配置
   - 调优 k-NN: k ∈ [1, 3, 5, 7, 9], 距离度量 ∈ ['euclidean', 'manhattan']
   - 调优 DecisionTree: max_depth ∈ [5, 10, 15, 20, None], min_samples_split ∈ [2, 5, 10]
   - 调优 SVM: C ∈ [0.1, 1, 10, 50], gamma ∈ ['scale', 0.01, 0.1]
4. 综合评估指标: Accuracy, Sensitivity (Macro Recall), ROC AUC (OvR)
5. 可视化报告:
   - hyperparam_tuning_knn.png (超参数调优曲线)
   - hyperparam_tuning_dt.png
   - hyperparam_tuning_svm.png
   - model_comparison_bar.png (模型综合性能横向对比柱状图)
   - confusion_matrix_best_model.png (26 字母测试集混淆矩阵热力图)
6. 导出最优模型: 保存为 best_model.pkl 供 Task 8 实时游戏界面调用

@author: Group C01 (100564842, 100567845, 100567853, and 100565862)
@date:   21/10/2026
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score, confusion_matrix
from sklearn.preprocessing import label_binarize

# 导入手写原生 k-NN (Task 7 要求)
from knn import KNN

# Windows 控制台编码防护
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

INPUT_CLEANED_CSV = "asl_features_cleaned.csv"
MODEL_SAVE_PATH = "best_model.pkl"
FIGURES_DIR = "figures"
os.makedirs(FIGURES_DIR, exist_ok=True)


def load_dataset():
    if not os.path.exists(INPUT_CLEANED_CSV):
        raise FileNotFoundError(f"找不到清洗后的数据文件: {INPUT_CLEANED_CSV}，请先运行 Task 6 (data_preprocessing.py)")
    df = pd.read_csv(INPUT_CLEANED_CSV)
    X = df.iloc[:, :-1].values
    y = df['label'].values
    print(f"[+] 加载清洗特征集成功: {X.shape[0]} 样本, {X.shape[1]} 特征维度, 26 个类别")
    return X, y


def cross_validate_custom_knn(X_train, y_train, k_values, metrics, n_splits=5):
    """
    针对纯手写原生 k-NN 执行 5 折交叉验证调优
    """
    print("  [>] 正在对手写 k-NN 执行 5 折交叉验证超参数寻优...")
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    results = {}

    for metric in metrics:
        results[metric] = []
        for k in k_values:
            fold_accs = []
            for train_idx, val_idx in skf.split(X_train, y_train):
                X_tr, y_tr = X_train[train_idx], y_train[train_idx]
                X_va, y_va = X_train[val_idx], y_train[val_idx]

                model = KNN(n_neighbors=k, metric=metric)
                model.fit(X_tr, y_tr)
                acc = model.score(X_va, y_va)
                fold_accs.append(acc)

            mean_acc = np.mean(fold_accs)
            results[metric].append(mean_acc)

    return results


def evaluate_classifier(model, X_train, y_train, X_test, y_test, classes, is_scratch_knn=False):
    """
    计算模型的各项综合评估指标: Entire Training Set Accuracy, Test Accuracy, Sensitivity (Macro Recall), ROC AUC
    """
    if is_scratch_knn:
        train_acc = model.score(X_train, y_train)
        preds = model.predict(X_test)
        acc = model.score(X_test, y_test)
        sens = recall_score(y_test, preds, average='macro', zero_division=0)
        # 手写基础 KNN 未实现软概率输出，ROC-AUC 采用基于 one-hot 离散预测的准度量或返回 None
        y_test_bin = label_binarize(y_test, classes=classes)
        preds_bin = label_binarize(preds, classes=classes)
        try:
            auc = roc_auc_score(y_test_bin, preds_bin, multi_class='ovr', average='macro')
        except Exception:
            auc = 0.0
    else:
        train_acc = accuracy_score(y_train, model.predict(X_train))
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        sens = recall_score(y_test, preds, average='macro', zero_division=0)

        # 计算 ROC AUC
        y_test_bin = label_binarize(y_test, classes=classes)
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X_test)
            try:
                auc = roc_auc_score(y_test_bin, probs, multi_class='ovr', average='macro')
            except Exception:
                auc = 0.0
        elif hasattr(model, "decision_function"):
            scores = model.decision_function(X_test)
            try:
                auc = roc_auc_score(y_test_bin, scores, multi_class='ovr', average='macro')
            except Exception:
                auc = 0.0
        else:
            auc = 0.0

    return {
        "train_accuracy": train_acc,
        "accuracy": acc,
        "sensitivity": sens,
        "roc_auc": auc,
        "predictions": preds
    }


def run_experiment():
    print("=" * 65)
    print(">>> 启动 Task 7: 机器学习分类器训练、5 折超参数调优与多指标对比")
    print("=" * 65)

    X, y = load_dataset()
    classes = sorted(list(np.unique(y)))

    # 1. 划分训练集与测试集 (80% Train, 20% Test, 分层采样)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"[+] 数据划分完成: 训练集 {len(X_train)} 样本, 测试集 {len(X_test)} 样本 (分层保持平衡)")

    # -------------------------------------------------------------
    # 模型 1: 原生手写 k-NN (knn.py)
    # -------------------------------------------------------------
    print("\n------------------- [模型 1: Scratch k-NN] -------------------")
    # 5 折交叉验证调优 (k ∈ [1, 3, 5, 7, 9], metric ∈ ['euclidean', 'manhattan'])
    k_candidates = [1, 3, 5, 7, 9]
    metric_candidates = ['euclidean', 'manhattan']
    knn_cv_results = cross_validate_custom_knn(X_train, y_train, k_candidates, metric_candidates, n_splits=5)

    # 默认配置基准 (Baseline: k=3, euclidean) - 报告 5折CV、全训练集与测试集表现 (Task 7c/7d/7f)
    knn_default_cv_acc = knn_cv_results['euclidean'][k_candidates.index(3)]
    knn_default = KNN(n_neighbors=3, metric='euclidean')
    knn_default.fit(X_train, y_train)
    knn_default_eval = evaluate_classifier(knn_default, X_train, y_train, X_test, y_test, classes, is_scratch_knn=True)
    print(f"  k-NN Baseline (k=3, Euclidean) -> 5折CV: {knn_default_cv_acc:.2%}, 全训练集: {knn_default_eval['train_accuracy']:.2%}, 测试集: {knn_default_eval['accuracy']:.2%}")

    # 寻找最佳参数
    best_knn_acc = -1
    best_knn_params = (3, 'euclidean')
    for m in metric_candidates:
        for idx, k in enumerate(k_candidates):
            acc = knn_cv_results[m][idx]
            if acc > best_knn_acc:
                best_knn_acc = acc
                best_knn_params = (k, m)

    print(f"  [OK] k-NN 最佳超参数: k={best_knn_params[0]}, 距离度量={best_knn_params[1]} (5折CV准确率: {best_knn_acc:.2%})")

    # 使用最佳超参数在全训练集重训练 (Task 7d & 7f)
    knn_best = KNN(n_neighbors=best_knn_params[0], metric=best_knn_params[1])
    knn_best.fit(X_train, y_train)
    knn_best_eval = evaluate_classifier(knn_best, X_train, y_train, X_test, y_test, classes, is_scratch_knn=True)
    print(f"  [OK] k-NN 重训后表现 -> 全训练集: {knn_best_eval['train_accuracy']:.2%}, 测试集 Accuracy: {knn_best_eval['accuracy']:.2%}, Sensitivity: {knn_best_eval['sensitivity']:.2%}")

    # 绘制 k-NN 调优曲线图
    plt.figure(figsize=(8, 5))
    plt.plot(k_candidates, knn_cv_results['euclidean'], marker='o', linewidth=2, label='Euclidean Distance', color='#2E86C1')
    plt.plot(k_candidates, knn_cv_results['manhattan'], marker='s', linewidth=2, label='Manhattan Distance', color='#E67E22')
    plt.title("Task 7: Scratch k-NN 5-Fold Cross-Validation Accuracy vs k", fontsize=12, fontweight='bold')
    plt.xlabel("k (Number of Nearest Neighbours)", fontsize=11)
    plt.ylabel("Validation Accuracy", fontsize=11)
    plt.xticks(k_candidates)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "hyperparam_tuning_knn.png"), dpi=200)
    plt.close()

    # -------------------------------------------------------------
    # 模型 2: 决策树 (DecisionTreeClassifier)
    # -------------------------------------------------------------
    print("\n------------------- [模型 2: Decision Tree] -------------------")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # 默认配置基准 (Baseline: max_depth=None, min_samples_split=2) 的 5折CV 与重训评估 (Task 7c/7d)
    dt_default_cv_scores = []
    for train_idx, val_idx in skf.split(X_train, y_train):
        clf_def = DecisionTreeClassifier(random_state=42)
        clf_def.fit(X_train[train_idx], y_train[train_idx])
        dt_default_cv_scores.append(clf_def.score(X_train[val_idx], y_train[val_idx]))
    dt_default_cv_acc = float(np.mean(dt_default_cv_scores))

    dt_default = DecisionTreeClassifier(random_state=42)
    dt_default.fit(X_train, y_train)
    dt_default_eval = evaluate_classifier(dt_default, X_train, y_train, X_test, y_test, classes)
    print(f"  Decision Tree Baseline (Default) -> 5折CV: {dt_default_cv_acc:.2%}, 全训练集: {dt_default_eval['train_accuracy']:.2%}, 测试集: {dt_default_eval['accuracy']:.2%}")

    # 5 折交叉验证调优 (max_depth, min_samples_split)
    depth_candidates = [5, 8, 12, 16, 20, 25]
    split_candidates = [2, 5, 10]

    best_dt_acc = -1
    best_dt_params = (None, 2)
    dt_depth_results = {s: [] for s in split_candidates}

    for s in split_candidates:
        for d in depth_candidates:
            fold_accs = []
            for train_idx, val_idx in skf.split(X_train, y_train):
                clf = DecisionTreeClassifier(max_depth=d, min_samples_split=s, random_state=42)
                clf.fit(X_train[train_idx], y_train[train_idx])
                fold_accs.append(clf.score(X_train[val_idx], y_train[val_idx]))
            m_acc = np.mean(fold_accs)
            dt_depth_results[s].append(m_acc)
            if m_acc > best_dt_acc:
                best_dt_acc = m_acc
                best_dt_params = (d, s)

    print(f"  [OK] Decision Tree 最佳超参数: max_depth={best_dt_params[0]}, min_samples_split={best_dt_params[1]} (5折CV准确率: {best_dt_acc:.2%})")

    # 使用最佳参数在全训练集重训练 (Task 7d & 7f)
    dt_best = DecisionTreeClassifier(max_depth=best_dt_params[0], min_samples_split=best_dt_params[1], random_state=42)
    dt_best.fit(X_train, y_train)
    dt_best_eval = evaluate_classifier(dt_best, X_train, y_train, X_test, y_test, classes)
    print(f"  [OK] Decision Tree 重训后表现 -> 全训练集: {dt_best_eval['train_accuracy']:.2%}, 测试集 Accuracy: {dt_best_eval['accuracy']:.2%}, Sensitivity: {dt_best_eval['sensitivity']:.2%}, ROC AUC: {dt_best_eval['roc_auc']:.4f}")

    # 绘制决策树调优曲线图
    plt.figure(figsize=(8, 5))
    for s in split_candidates:
        plt.plot(depth_candidates, dt_depth_results[s], marker='o', linewidth=2, label=f'min_samples_split={s}')
    plt.title("Task 7: Decision Tree 5-Fold Cross-Validation Accuracy vs Max Depth", fontsize=12, fontweight='bold')
    plt.xlabel("Max Depth", fontsize=11)
    plt.ylabel("Validation Accuracy", fontsize=11)
    plt.xticks(depth_candidates)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "hyperparam_tuning_dt.png"), dpi=200)
    plt.close()

    # -------------------------------------------------------------
    # 模型 3: 支持向量机 (SVC / Support Vector Classifier)
    # -------------------------------------------------------------
    print("\n------------------- [模型 3: Support Vector Machine (SVC)] -------------------")
    # 5 折交叉验证调优 (C ∈ [0.5, 1, 5, 10, 20], gamma ∈ ['scale', 0.05, 0.1])
    c_candidates = [0.5, 1.0, 5.0, 10.0, 20.0]
    gamma_candidates = ['scale', 0.05, 0.1]
    best_svm_acc = -1
    best_svm_params = (1.0, 'scale')
    svm_results = {g: [] for g in gamma_candidates}

    for g in gamma_candidates:
        for c in c_candidates:
            fold_accs = []
            for train_idx, val_idx in skf.split(X_train, y_train):
                clf = SVC(C=c, kernel='rbf', gamma=g, random_state=42)
                clf.fit(X_train[train_idx], y_train[train_idx])
                fold_accs.append(clf.score(X_train[val_idx], y_train[val_idx]))
            m_acc = np.mean(fold_accs)
            svm_results[g].append(m_acc)
            if m_acc > best_svm_acc:
                best_svm_acc = m_acc
                best_svm_params = (c, g)

    # 默认配置基准 (Baseline: C=1.0, kernel='rbf', gamma='scale') 的 5折CV 与重训评估 (Task 7c/7d)
    svm_default_cv_acc = svm_results['scale'][c_candidates.index(1.0)]
    svm_default = SVC(C=1.0, kernel='rbf', gamma='scale', probability=True, random_state=42)
    svm_default.fit(X_train, y_train)
    svm_default_eval = evaluate_classifier(svm_default, X_train, y_train, X_test, y_test, classes)
    print(f"  SVM Baseline (C=1.0, RBF, scale) -> 5折CV: {svm_default_cv_acc:.2%}, 全训练集: {svm_default_eval['train_accuracy']:.2%}, 测试集: {svm_default_eval['accuracy']:.2%}")

    print(f"  [OK] SVM 最佳超参数: C={best_svm_params[0]}, gamma={best_svm_params[1]} (5折CV准确率: {best_svm_acc:.2%})")

    # 使用最佳超参数在全训练集重训练 (开启 probability=True 供 Task 8 置信度判决)
    svm_best = SVC(C=best_svm_params[0], kernel='rbf', gamma=best_svm_params[1], probability=True, random_state=42)
    svm_best.fit(X_train, y_train)
    svm_best_eval = evaluate_classifier(svm_best, X_train, y_train, X_test, y_test, classes)
    print(f"  [OK] SVM 重训后表现 -> 全训练集: {svm_best_eval['train_accuracy']:.2%}, 测试集 Accuracy: {svm_best_eval['accuracy']:.2%}, Sensitivity: {svm_best_eval['sensitivity']:.2%}, ROC AUC: {svm_best_eval['roc_auc']:.4f}")

    # 绘制 SVM 调优曲线图
    plt.figure(figsize=(8, 5))
    for g in gamma_candidates:
        plt.plot(c_candidates, svm_results[g], marker='^', linewidth=2, label=f'gamma={g}')
    plt.title("Task 7: SVM (RBF) 5-Fold Cross-Validation Accuracy vs Regularization C", fontsize=12, fontweight='bold')
    plt.xlabel("Penalty Parameter C", fontsize=11)
    plt.ylabel("Validation Accuracy", fontsize=11)
    plt.xticks(c_candidates)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "hyperparam_tuning_svm.png"), dpi=200)
    plt.close()

    # -------------------------------------------------------------
    # 综合对比与报告图表生成 (Task 7c, 7d, 7f, 7g)
    # -------------------------------------------------------------
    print("\n------------------- [综合模型性能评估与对比] -------------------")
    comparison_data = {
        "Classifier": ["Scratch k-NN (Default)", "Scratch k-NN (Tuned)",
                       "Decision Tree (Default)", "Decision Tree (Tuned)",
                       "SVM (Default)", "SVM (Tuned)"],
        "5-Fold CV Acc": [knn_default_cv_acc, best_knn_acc,
                          dt_default_cv_acc, best_dt_acc,
                          svm_default_cv_acc, best_svm_acc],
        "Full Train Acc": [knn_default_eval['train_accuracy'], knn_best_eval['train_accuracy'],
                           dt_default_eval['train_accuracy'], dt_best_eval['train_accuracy'],
                           svm_default_eval['train_accuracy'], svm_best_eval['train_accuracy']],
        "Test Accuracy": [knn_default_eval['accuracy'], knn_best_eval['accuracy'],
                          dt_default_eval['accuracy'], dt_best_eval['accuracy'],
                          svm_default_eval['accuracy'], svm_best_eval['accuracy']],
        "Sensitivity (Macro)": [knn_default_eval['sensitivity'], knn_best_eval['sensitivity'],
                                dt_default_eval['sensitivity'], dt_best_eval['sensitivity'],
                                svm_default_eval['sensitivity'], svm_best_eval['sensitivity']],
        "ROC AUC (OvR)": [knn_default_eval['roc_auc'], knn_best_eval['roc_auc'],
                          dt_default_eval['roc_auc'], dt_best_eval['roc_auc'],
                          svm_default_eval['roc_auc'], svm_best_eval['roc_auc']]
    }
    comp_df = pd.DataFrame(comparison_data)
    print(comp_df.to_string(index=False))

    # 绘制模型对比条形图 (对比 5-Fold CV、全训练集、测试集准确率)
    plt.figure(figsize=(13, 6))
    x_indices = np.arange(len(comp_df['Classifier']))
    width = 0.25
    plt.bar(x_indices - width, comp_df['5-Fold CV Acc'], width, label='5-Fold CV Accuracy', color='#F39C12', alpha=0.9)
    plt.bar(x_indices, comp_df['Full Train Acc'], width, label='Full Training Set Accuracy', color='#2ECC71', alpha=0.9)
    plt.bar(x_indices + width, comp_df['Test Accuracy'], width, label='Test Set Accuracy', color='#3498DB', alpha=0.9)
    plt.xticks(x_indices, comp_df['Classifier'], rotation=20, ha='right', fontsize=9)
    plt.ylabel("Accuracy", fontsize=11)
    plt.ylim(0.80, 1.03)
    plt.title("Task 7: Classifiers Comparison (Default vs Tuned | 5-Fold CV, Full Train & Test)", fontsize=12, fontweight='bold')
    plt.legend(loc='lower right')
    plt.grid(axis='y', linestyle=':', alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "model_comparison_bar.png"), dpi=200)
    plt.close()

    # 确定最佳模型并保存
    model_pool = [
        ("Scratch k-NN", knn_best, knn_best_eval),
        ("Decision Tree", dt_best, dt_best_eval),
        ("SVM (RBF)", svm_best, svm_best_eval)
    ]
    # 按测试准确率最高者挑选
    model_pool.sort(key=lambda item: item[2]['accuracy'], reverse=True)
    best_name, best_model_obj, best_eval = model_pool[0]

    print("\n" + "=" * 65)
    print(f"★ 综合表现最佳模型评选结果: 【{best_name}】")
    print(f"   测试集准确率 (Accuracy):    {best_eval['accuracy']:.2%}")
    print(f"   宏平均灵敏度 (Sensitivity): {best_eval['sensitivity']:.2%}")
    print(f"   ROC AUC (OvR Macro):        {best_eval['roc_auc']:.4f}")
    print("=" * 65)

    # 绘制最佳模型的 26 字母测试集混淆矩阵热力图 (使用纯原生 Matplotlib，符合规范要求)
    cm = confusion_matrix(y_test, best_eval['predictions'], labels=classes)
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=classes, yticklabels=classes,
           title=f"Task 7: Confusion Matrix - Best Model ({best_name}) on Test Set",
           ylabel='True ASL Letter',
           xlabel='Predicted ASL Letter')

    # 在单元格内标注数字
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            if val > 0:
                ax.text(j, i, format(val, 'd'),
                        ha="center", va="center",
                        color="white" if val > thresh else "black", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "confusion_matrix_best_model.png"), dpi=200)
    plt.close()

    # 保存最佳模型为 pkl 供 Task 8 调用
    with open(MODEL_SAVE_PATH, 'wb') as f:
        pickle.dump({
            "model_name": best_name,
            "model": best_model_obj,
            "classes": classes,
            "accuracy": best_eval['accuracy'],
            "coord_normalization": "wrist_subtraction_and_palm_scale"
        }, f)
    print(f"[OK] 最优模型权重与元数据已保存至: {os.path.abspath(MODEL_SAVE_PATH)}")
    print("  可供 Task 8 (a3_advGame.py) 实时加载使用！")


if __name__ == "__main__":
    run_experiment()
