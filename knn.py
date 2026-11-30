#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

Task 7: Pure Scratch k-NN Classifier (Strictly Python Standard Built-in Libraries Only)
The k-NN algorithm uses only the Python standard library.
It follows the scikit-learn fit, predict and score interface.

@author: Group C01 (100564842, 100567845, 100567853, and 100565862)
@date:   20/10/2026

"""

import math
from collections import Counter


class KNN:
    """
    K-nearest neighbours classifier implemented from scratch.
    """

    def __init__(self, n_neighbors=3, metric="euclidean"):
        """
        :param n_neighbors: Number of neighbours k (default 3).
        :param metric: Distance metric, either 'euclidean' or 'manhattan'.
        """
        self.k = n_neighbors
        self.metric = metric.lower()
        self.X_train = []
        self.y_train = []

    def _calc_distance(self, v1, v2):
        """Calculate the distance between two feature vectors using the Week 5 formula."""
        if self.metric == "manhattan":
            # 曼哈顿距离 (L1 范数): 各维度差值绝对值之和
            return sum(abs(a - b) for a, b in zip(v1, v2))
        else:
            # 默认欧氏距离 (L2 范数): 根号下各维度差值平方和
            return math.sqrt(sum((a - b) ** 2 for a, b in zip(v1, v2)))

    def fit(self, X, y):
        """
        Store training features and labels.
        :param X: Two-dimensional sequence of samples and features.
        :param y: One-dimensional sequence of labels.
        """
        self.X_train = [list(row) for row in X]
        self.y_train = list(y)
        return self

    def predict_one(self, sample):
        """Predict the class of one sample."""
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
        Predict classes for a batch of samples.
        :param X: Samples to classify.
        :return: A list of predicted labels.
        """
        return [self.predict_one(row) for row in X]

    def score(self, X, y):
        """
        Return the fraction of samples classified correctly.
        """
        preds = self.predict(X)
        correct = sum(1 for p, actual in zip(preds, y) if p == actual)
        return correct / max(1, len(y))


def tester():
    """Verify the scratch implementation with a small example dataset."""
    print("=== Scratch k-NN test ===")
    # 构造简单的二维分类玩具数据
    X_train = [[1.0, 1.0], [1.5, 1.2], [5.0, 5.0], [5.5, 4.8]]
    y_train = ['A', 'A', 'B', 'B']

    knn = KNN(n_neighbors=1, metric='euclidean')
    knn.fit(X_train, y_train)

    test_samples = [[1.2, 1.1], [5.2, 5.1]]
    preds = knn.predict(test_samples)
    print(f"Test samples: {test_samples}")
    print(f"Predicted labels (expected ['A', 'B']): {preds}")
    assert preds == ['A', 'B'], "Incorrect k-NN predictions."
    print("[OK] Scratch k-NN test passed.")


if __name__ == "__main__":
    tester()
