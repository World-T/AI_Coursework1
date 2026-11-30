#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

Task 5: Google MediaPipe 21 Hand Landmarks Feature Extractor
Process gesture images under dataset/ with MediaPipe to extract 21 3D landmarks.
Save the 63 features per image in asl_features.csv for Tasks 6 and 7.

@author: Group C01 (100564842, 100567845, 100567853, and 100565862)
@date:   20/10/2026

"""

import os
import csv
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

DATASET_DIR = "dataset"
MODEL_PATH = "hand_landmarker.task"
OUTPUT_CSV = "asl_features.csv"


def extract_all_features():
    if not os.path.exists(MODEL_PATH):
        print(f"[!] Model weights not found: {MODEL_PATH}")
        return

    if not os.path.exists(DATASET_DIR):
        print(f"[!] Dataset directory not found: {DATASET_DIR}")
        return

    # 初始化 Google MediaPipe HandLandmarker
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
    detector = vision.HandLandmarker.create_from_options(options)

    # 构建 CSV 表头: x0, y0, z0, x1, y1, z1, ..., x20, y20, z20, label
    header = []
    for i in range(21):
        header.extend([f"x_{i}", f"y_{i}", f"z_{i}"])
    header.append("label")

    rows = []
    total_images = 0
    success_count = 0
    fail_count = 0

    print(">>> Extracting 63 hand landmark features per image with MediaPipe...")

    # 遍历 A 到 Z 文件夹
    letters = sorted([d for d in os.listdir(DATASET_DIR) if os.path.isdir(os.path.join(DATASET_DIR, d))])

    for letter in letters:
        letter_dir = os.path.join(DATASET_DIR, letter)
        files = [f for f in os.listdir(letter_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        print(f"  [+] Processing letter {letter} ({len(files)} images)...")

        for file_name in files:
            img_path = os.path.join(letter_dir, file_name)
            total_images += 1

            try:
                mp_image = mp.Image.create_from_file(img_path)
                result = detector.detect(mp_image)

                if result.hand_landmarks:
                    # 成功检测出手势，提取 21 个点的 (x, y, z)
                    landmarks = result.hand_landmarks[0]
                    feat = []
                    for lm in landmarks:
                        feat.extend([lm.x, lm.y, lm.z])
                    feat.append(letter)
                    rows.append(feat)
                    success_count += 1
                else:
                    # 按照作业 Task 5 要求：若未检出，填 63 个 0，并在 Task 6 中作为噪声处理
                    feat = [0.0] * 63
                    feat.append(letter)
                    rows.append(feat)
                    fail_count += 1
            except Exception as e:
                print(f"    [!] Failed to read image {file_name}: {e}")
                fail_count += 1

    # 写入 CSV 文件
    with open(OUTPUT_CSV, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

    print("\n" + "=" * 55)
    print(f"Feature extraction complete.")
    print(f"   Images scanned: {total_images}")
    print(f"   Hands detected: {success_count} ({success_count/max(1, total_images)*100:.1f}%)")
    print(f"   Failed detections or reads: {fail_count}")
    print(f"Results saved to: {os.path.abspath(OUTPUT_CSV)}")
    print("=" * 55)


if __name__ == "__main__":
    extract_all_features()
