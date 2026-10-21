#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

Task 7: Pure Scratch k-NN Classifier (Strictly Python Standard Built-in Libraries Only)
严格仅使用 Python 原生内置标准库从零编写的 k-NN 算法，严禁使用任何第三方机器学习库。
兼容 scikit-learn 标准接口规范 (fit, predict, score)。

@author: [Group Number] (100564842, 100567845, 100567853, and 100565862)
@date:   20/10/2026

"""

import math
from collections import Counter


class KNN:
    """
    K-Nearest Neighbours 分类器 (纯手写原生实现)
    """

    def __init__(self, n_neighbors=3, metric="euclidean"):
        """
        :param n_neighbors: 近邻数 k (默认 3)
        :param metric: 距离度量方式，支持 'euclidean' (欧氏距离) 或 'manhattan' (曼哈顿距离)
        """
        self.k = n_neighbors
        self.metric = metric.lower()
        self.X_train = []
        self.y_train = []

    def _calc_distance(self, v1, v2):
        """计算两个特征向量之间的几何距离 (Week 5 实验标准公式)"""
        if self.metric == "manhattan":
            # 曼哈顿距离 (L1 范数): 各维度差值绝对值之和
            return sum(abs(a - b) for a, b in zip(v1, v2))
        else:
            # 默认欧氏距离 (L2 范数): 根号下各维度差值平方和
            return math.sqrt(sum((a - b) ** 2 for a, b in zip(v1, v2)))

    def fit(self, X, y):
        """
        存储训练集特征与标签
        :param X: 二维列表或数组 (样本数, 特征数)
        :param y: 一维列表或数组 (样本标签)
        """
        self.X_train = [list(row) for row in X]
        self.y_train = list(y)
        return self

    def predict_one(self, sample):
        """预测单个待测样本的类别"""
        # 1. 计算待测样本与所有训练样本的距离
        distances = []
        for i, train_sample in enumerate(self.X_train):
            d = self._calc_distance(sample, train_sample)
            distances.append((d, self.y_train[i]))

        # 2. 按距离升序排序，截取前 k 个最近邻居
        distances.sort(key=lambda x: x[0])
        k_nearest_labels = [label for _, label in distances[:self.k]]

        # 3. 多数投票表决 (Majority Voting)
        vote_counts = Counter(k_nearest_labels)
        most_common = vote_counts.most_common(1)
        return most_common[0][0]

    def predict(self, X):
        """
        批量预测多个待测样本
        :param X: 待测特征集
        :return: 预测标签列表
        """
        return [self.predict_one(row) for row in X]

    def score(self, X, y):
        """
        计算模型预测准确率 (Accuracy = 正确预测数 / 总样本数)
        """
        preds = self.predict(X)
        correct = sum(1 for p, actual in zip(preds, y) if p == actual)
        return correct / max(1, len(y))


def tester():
    """独立单元测试，使用简易数据验证手写逻辑"""
    print("=== 测试手写 KNN 核心算法 ===")
    # 构造简单的二维分类玩具数据
    X_train = [[1.0, 1.0], [1.5, 1.2], [5.0, 5.0], [5.5, 4.8]]
    y_train = ['A', 'A', 'B', 'B']

    knn = KNN(n_neighbors=1, metric='euclidean')
    knn.fit(X_train, y_train)

    test_samples = [[1.2, 1.1], [5.2, 5.1]]
    preds = knn.predict(test_samples)
    print(f"待测样本: {test_samples}")
    print(f"预测标签 (期望 ['A', 'B']): {preds}")
    assert preds == ['A', 'B'], "KNN 预测错误！"
    print("[OK] 原生手写 KNN 基础测试 100% 通过！")


if __name__ == "__main__":
    tester()
