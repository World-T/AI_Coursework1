# CMP-6058A Artificial Intelligence — Coursework 1: Hinger Game & ASL Gesture HCI

- **Module:** CMP-6058A Artificial Intelligence (University of East Anglia)
- **Group:** C01 (`100564842`, `100567845`, `100567853`, `100565862`)
- **Repository:** https://github.com/World-T/AI_Coursework1

---

## 1. Overview

This repository contains our Group C01 implementation for AI Coursework 1, covering two linked parts:

- **Part 1 (Hinger Game & Search):** Implements the 5×5 Hinger board state (`a1_state.py`), adversarial search agents with Minimax, Alpha-Beta pruning, and Monte Carlo Tree Search (`a2_agent.py`), and the turn-based game loop (`a3_game.py`).
- **Part 2 (ASL Recognition & HCI):** Uses a self-collected dataset of 1,040 static ASL images (A–Z) to extract 21 3D hand landmarks via MediaPipe (`extract_features.py`), cleans and normalises the 63-dimensional features (`data_preprocessing.py`), trains and compares a pure-Python scratch k-NN (`knn.py`) against Decision Tree and SVM classifiers (`training_and_optimisation.py`), and deploys the best model into the Hinger game via a console HCI (`a3_advGame.py`) and an optional Pygame GUI (`a3_game_gui.py`).

---

## 2. Project Structure

| File / Folder | Description |
| :--- | :--- |
| `a1_state.py` | Task 1: `State` class (5×5 board, 8-neighbour adjacency, DFS region count, hinger detection, move scoring, `successors()`). |
| `a2_agent.py` | Task 2 & 2\*: `Agent` class supporting `minimax`, `alphabeta` (with move ordering), and `mcts` (UCB1 + heuristic rollout). |
| `a3_game.py` | Task 3: Console referee loop `play(state, agentA, agentB)` with turn alternation and illegal-move forfeiture (Section 3.3). |
| `extract_features.py` | Task 5: Extracts 63D hand landmark vectors from `dataset/` using MediaPipe into `asl_features.csv`. |
| `data_preprocessing.py` | Task 6: EDA, noise/duplicate/outlier cleaning, wrist-origin translation & palm-scale normalisation, and 2D PCA plot. |
| `knn.py` | Task 7: From-scratch k-NN classifier using only Python standard built-in libraries (`math`, `collections`). |
| `training_and_optimisation.py` | Task 7: 80/20 stratified split, 5-fold CV tuning for k-NN / Decision Tree / SVM, plots, and saving `best_model.pkl`. |
| `a3_advGame.py` | Task 8: Official HCI game loop keeping `best_model.pkl` in memory with `get_move()` (test image, webcam, or keyboard). |
| `a3_game_gui.py` | Task 3 & 8\* Extension: Pygame GUI with live webcam gesture preview, dwell-time confirmation, turn timer, and replay logs. |
| `dataset/` | Task 4: 1,040 cropped 256×256 ASL images (40 per letter, A–Z). |
| `asl_features.csv` / `asl_features_cleaned.csv` | Raw (1,040 rows) and cleaned/normalised (1,034 rows) 63D feature tables. |
| `best_model.pkl` / `hand_landmarker.task` | Trained best classifier (Tuned SVM RBF) and MediaPipe hand landmark model bundle. |
| `figures/` | Generated EDA, PCA, 5-fold CV tuning curves, model comparison bar chart, and confusion matrix. |
| `requirements.txt` | Python package dependencies. |

---

## 3. Setup & How to Run

### Environment Setup

Tested on **Python 3.12** (3.12.15). Install dependencies with:

```bash
pip install -r requirements.txt
```

On UEA lab PCs (following Coursework Appendix A), create a dedicated Conda environment first:

```bash
conda create -n "AI-CW" "python<3.13" -y
conda activate AI-CW
pip install -r requirements.txt
```

### Running the Code

```bash
# Part 1: Hinger Game
python a1_state.py                   # Run State unit tests (Figure 1.1 states s1 -> s2 -> s3)
python a2_agent.py                   # Benchmark Minimax, Alpha-Beta, and MCTS
python a3_game.py                    # Start console Hinger match (Human vs AI / AI vs AI)

# Part 2: Feature Extraction, Preprocessing & Model Training
python extract_features.py           # Generate asl_features.csv from dataset/
python data_preprocessing.py         # Clean, normalise, plot EDA/PCA, save asl_features_cleaned.csv
python knn.py                        # Run standalone test for scratch k-NN
python training_and_optimisation.py  # 5-fold CV tuning, comparison plots, save best_model.pkl

# Task 8: Gesture HCI Deployment
python a3_advGame.py                 # Official HCI console game (image path / webcam / keyboard)
python a3_game_gui.py                # Pygame GUI with live webcam gesture control
```

---

## 4. Methods & Key Results

### Data Preparation (Task 6)

- **Raw dataset:** 1,040 images (40 per letter across A–Z).
- **Cleaning:** Removed 5 all-zero MediaPipe detection failures (`C`: 5) and 1 exact duplicate (`F`: 1). A 3×IQR geometric reach check found 0 anatomical outliers, leaving **1,034 valid samples**.
- **Geometric Normalisation:** For each hand independently, all 21 landmarks are translated so the wrist (Landmark 0) lies at `(0, 0, 0)`, then divided by the Euclidean distance from the wrist to the middle-finger MCP joint (Landmark 9) to achieve translation and scale invariance without data leakage.
- **PCA Visualisation:** 2D PCA retains **76.08%** of total variance (PC1: 61.99%, PC2: 14.09%) and is plotted in `figures/pca_asl_clusters.png`; all 63 normalised dimensions are kept for classification.

### Classifier Comparison (Task 7)

Using an **80/20 stratified split** (827 training / 207 test samples) and **5-fold stratified cross-validation** on the training set:

| Classifier | Configuration | 5-Fold CV Acc | Full Train Acc | Test Acc | Macro Sensitivity | ROC AUC (OvR) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Scratch k-NN (Default) | `k=3, euclidean` | 98.55% | 99.76% | 98.55% | 98.56% | 0.9925 |
| Scratch k-NN (Tuned) | `k=1, euclidean` | 99.52% | 100.00% | 99.03% | 99.04% | 0.9950 |
| Decision Tree (Default) | Default (`max_depth=None`) | 94.68% | 100.00% | 93.24% | 93.13% | 0.9643 |
| Decision Tree (Tuned) | `max_depth=12, min_samples_split=2` | 94.68% | 99.88% | 93.72% | 93.68% | 0.9672 |
| SVM RBF (Default) | `C=1.0, gamma=scale` | 91.30% | 93.23% | 93.24% | 93.27% | 0.9985 |
| **SVM RBF (Tuned — Selected)** | **`C=20.0, gamma=scale`** | **99.64%** | **100.00%** | **99.52%** | **99.52%** | **1.0000** |

The tuned **SVM (RBF, `C=20.0, gamma=scale`)** achieved the highest 5-fold CV accuracy (99.64%) and test accuracy (99.52%, only 1 misclassification out of 207 test samples) and was exported as `best_model.pkl` for Task 8. All plots are saved in `figures/`.

---

## 5. AI Usage Declaration (AMBER Policy)

In accordance with the module's **AMBER** AI usage policy, generative AI tools were used within the permitted scope to assist with code implementation, refactoring, debugging, structuring documentation, and conceptual learning. All 1,040 ASL dataset images were collected by Group C01 members, and all scripts and experiments were executed, reviewed, and verified locally by the group.
