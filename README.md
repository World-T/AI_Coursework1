# Artificial Intelligence Coursework 1: Hinger Game & ASL Gesture HCI

**School of Computing Sciences, University of East Anglia (UEA)**  
**Module:** CMP-6058A / CMP-5058A / CMP-7058A Artificial Intelligence  
**Team / Group:** Group C01 (Student IDs: `100564842`, `100567845`, `100567853`, `100565862`)  
**GitHub Repository:** [https://github.com/World-T/AI_Coursework1](https://github.com/World-T/AI_Coursework1)

---

## 📖 Project Overview

This repository contains the complete implementation for **AI Coursework 1**, divided into two interconnected parts:
1. **Part 1: Combinatorial Game Theory (Hinger)**
   - Mathematical state representation of the 5×5 Hinger grid, 8-neighbour adjacency, connected region calculation, and hinger cell identification.
   - Intelligent adversarial game agents implementing **Minimax**, **Alpha-Beta Pruning**, and higher-order **Monte Carlo Tree Search (MCTS)** with dynamic UCB1 exploration.
   - Turn-based referee engine and a modern, high-DPI responsive **Pygame GUI** with match history export, move timers, and board analytics.
2. **Part 2: Machine Learning & Human-Computer Interaction (ASL Gesture HCI)**
   - Custom dataset collection of **1,040 images** across 26 ASL static letters (A–Z) from 4 group members under controlled conditions.
   - Automated 3D hand landmark extraction (21 joints, 63 coordinates) via Google MediaPipe.
   - Robust feature engineering with **translation invariance** (wrist centered at origin) and **scale invariance** (wrist-to-MCP9 normalization), alongside 2D PCA cluster analysis.
   - **Scratch k-NN Classifier** implemented purely using Python 3 standard built-in libraries (zero third-party ML packages), thoroughly benchmarked against Decision Trees and Support Vector Machines (SVM).
   - Real-time gesture recognition HCI integrated into the Hinger game loop via webcam stream or test images with rolling majority-voting debounce filters.

---

## 📁 Repository Directory Structure

```text
AI_Coursework1/
├── a1_state.py                   # Task 1: Hinger game board state representation & connectivity
├── a2_agent.py                   # Task 2: Baseline Minimax and Alpha-Beta pruning AI agent
├── a2_agent higher.py            # Task 2 (*): Higher-tier MCTS agent with dynamic UCB1 exploration
├── a3_game.py                    # Task 3: Core game referee loop and match engine
├── a3_advGame.py                 # Task 8: Official HCI interface deploying trained model via get_move()
├── a3_game_gui.py                # Task 3 & 8 (*): Advanced interactive Pygame GUI with live ASL webcam control
│
├── extract_features.py           # Task 5: 63D landmark extraction from raw images via MediaPipe
├── data_preprocessing.py         # Task 6: Data cleaning, scale/translation normalization & PCA
├── knn.py                        # Task 7: Pure scratch k-NN classifier (Python standard library only)
├── training_and_optimisation.py  # Task 7: 5-Fold cross-validation tuning, ROC/AUC & model comparison
│
├── dataset/                      # Task 4: Custom ASL image dataset (1,040 images, 256x256, A-Z)
│   ├── A/                        # Format: {studentID}_{letter}_{example}.jpg
│   ├── B/
│   └── ... (Z/)
│
├── figures/                      # Generated figures for EDA, PCA, tuning curves & evaluation
│   ├── eda_class_distribution.png
│   ├── pca_asl_clusters.png
│   ├── hyperparam_tuning_knn.png
│   ├── hyperparam_tuning_dt.png
│   ├── hyperparam_tuning_svm.png
│   ├── model_comparison_bar.png
│   └── confusion_matrix_best_model.png
│
├── docs/                         # Official coursework specifications & appendix guidelines
│   ├── AI coursework appendix.pdf
│   └── Coursework_Specification_{001}.pdf
│
├── asl_features.csv              # Task 5: Extracted 63D raw landmark coordinates (1,040 rows)
├── asl_features_cleaned.csv      # Task 6: Cleaned & normalized 63D feature dataset (1,035 valid rows)
├── best_model.pkl                # Task 7: Serialized best-performing classifier (Tuned SVM RBF)
├── hand_landmarker.task          # MediaPipe HandLandmarker pre-trained model bundle
├── requirements.txt              # Project Python dependencies (pinned for lab compatibility)
├── README.md                     # Comprehensive technical documentation & run instructions
└── .gitignore                    # Git tracking rules
```

---

## ⚙️ Environment Setup & Dependencies

### Python Version
The codebase is fully compatible with **Python 3.10, 3.11, and 3.12**.

> [!IMPORTANT]
> **NumPy Compatibility Note (per Coursework Appendix A):**  
> Google MediaPipe requires `numpy < 2.0.0`. On modern Python 3.12 / 3.13 environments, installing NumPy 2.x will trigger `DLL load failed: _multiarray_umath`. Therefore, `numpy` is strictly pinned to `>=1.24.0,<2.0.0` in `requirements.txt`.

### Installation on Personal Computer
```bash
# Clone the repository
git clone https://github.com/World-T/AI_Coursework1.git
cd AI_Coursework1

# (Optional but recommended) Create and activate virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Installation on UEA CMP Lab PCs (SCI 0.59)
UEA lab computers come with Anaconda and Spyder pre-installed:
```bash
# In Anaconda Prompt:
conda create -n "AI-CW" "python<3.13" -y
conda activate AI-CW
cd path\to\AI_Coursework1
pip install -r requirements.txt
conda install spyder "numpy<2" -y
spyder
```

---

## 🚀 Execution Guide (Task by Task)

### Part 1: Hinger Combinatorial Game

#### Task 1: Hinger State Representation & Validation
Executes automated validation for board adjacency, 8-connectivity region counting, and Hinger cell detection matching Specification Figure 1.1 (State s1 $\to$ s2 $\to$ s3).
```bash
python a1_state.py
```

#### Task 2: AI Agents (Minimax, Alpha-Beta, MCTS)
- Run baseline Minimax and Alpha-Beta agent demonstrations:
  ```bash
  python a2_agent.py
  ```
- Run advanced Monte Carlo Tree Search (MCTS) tournament agent:
  ```bash
  python "a2_agent higher.py"
  ```

#### Task 3: Match Engine & Interactive GUI
- **Console Game Referee Loop:**
  Simulates full games between AI agents or human vs AI with illegal-move forfeiture handling:
  ```bash
  python a3_game.py
  ```
- **Modern Pygame Dark-Theme GUI (Extension \*):**
  Full graphical interface supporting human mouse/keyboard input, AI vs AI observation, move history replay, and configurable turn timers:
  ```bash
  python a3_game_gui.py
  ```

---

### Part 2: ASL Recognition & HCI System

#### Task 4: Dataset Collection
All 1,040 images are stored under `dataset/{A-Z}/` following the required naming convention: `{studentID}_{ASL-sign}_{example-number}.jpg` (40 samples per letter, 256×256 pixels, centered right hand).

#### Task 5: 3D Landmark Extraction (63D Vectors)
Processes all images in `dataset/` with MediaPipe Hand Landmarker and generates `asl_features.csv` (unrecognized frames marked with zeros as noise):
```bash
python extract_features.py
```

#### Task 6: Data Cleaning, Preprocessing & Feature Engineering
Filters out 5 noise/empty rows (yielding 1,035 valid samples), applies wrist-centered translation invariance and wrist-to-MCP9 scale invariance, runs 2D PCA, and exports `asl_features_cleaned.csv` and visualization charts to `figures/`:
```bash
python data_preprocessing.py
```

#### Task 7: Supervised Classifiers & Hyperparameter Tuning
- **Verify Pure Scratch k-NN (Standard Library Only):**
  ```bash
  python knn.py
  ```
- **Run Full 5-Fold Cross-Validation, Tuning & Comparison:**
  Trains and tunes Scratch k-NN, Decision Tree, and SVM; produces confusion matrix and tuning curves in `figures/`; saves the best classifier as `best_model.pkl`:
  ```bash
  python training_and_optimisation.py
  ```

#### Task 8: Human-Computer Interface (HCI) Deployment
- **Official Specification Interface (`get_move()`):**
  Runs the terminal-based interactive game where human moves are predicted from either test images or webcam capture:
  ```bash
  python a3_advGame.py
  ```
- **Live Pygame GUI with Real-time Camera Stream:**
  Launches the interactive GUI with real-time video preview, 6-frame rolling majority voting debounce, spacebar confirm or 1.5s dwell auto-commit, and 'Z' concession:
  ```bash
  python a3_game_gui.py
  ```

---

## 📊 Machine Learning Experimental Results (Task 7)

All models were evaluated on the stratified test split (**828 training samples / 207 test samples**, 20% hold-out):

| Classifier | Hyperparameter Configuration | Cross-Validation Score (5-Fold) | Test Set Accuracy | Macro Sensitivity (Recall) | Multiclass ROC AUC (OvR) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Scratch k-NN** *(Pure Stdlib)* | Metric = Euclidean, $k = 1$ | 98.79% | **99.03%** | 99.04% | 0.9950 |
| **Decision Tree** | Criterion = Gini, `max_depth = 15` | 95.89% | **96.14%** | 96.15% | 0.9800 |
| **Best Model: SVM (RBF)** | Kernel = RBF, $C = 20$, $\gamma = 0.1$ | **99.28%** | **99.52%** | **99.52%** | **1.0000** |

### Key Experimental Findings
1. **Feature Engineering Impact:** Spatial normalization (translating wrist to $(0,0,0)$ and dividing coordinates by wrist-to-middle-MCP distance) eliminates variance caused by camera distance and hand positioning.
2. **Classifier Comparison:** SVM with RBF kernel achieved near-perfect classification (only a single misclassification across 207 unseen test samples), significantly outperforming Decision Trees which suffered from axis-aligned splits on correlated landmark coordinates.
3. **Scratch k-NN Excellence:** The pure Python built-in k-NN implementation achieved **99.03% accuracy**, demonstrating that Euclidean distance in the normalized 63D landmark space provides highly separated class clusters (confirmed by the 76.06% variance explained in the 2D PCA projection).

All analytical plots are saved in `figures/`:
- `figures/eda_class_distribution.png`: Sample count per letter.
- `figures/pca_asl_clusters.png`: 2D PCA clustering of all 26 letters.
- `figures/hyperparam_tuning_knn.png`: Cross-validation accuracy across values of $k$.
- `figures/hyperparam_tuning_dt.png`: Tuning tree depth from 3 to 25.
- `figures/hyperparam_tuning_svm.png`: Tuning penalty parameter $C$ and $\gamma$.
- `figures/model_comparison_bar.png`: Side-by-side performance bar chart.
- `figures/confusion_matrix_best_model.png`: 26×26 letter confusion matrix for best SVM.

---

## 💡 Key Design & Engineering Highlights

1. **Strict Academic Compliance on Scratch k-NN:**
   `knn.py` is written **100% from scratch** using solely Python standard libraries (`math`, `collections.Counter`, etc.). No NumPy, SciPy, or scikit-learn is imported in `knn.py`. It implements a complete scikit-learn compatible API (`fit`, `predict`, `score`).
2. **Cross-Platform Resilient GUI (`safe_load_font`):**
   Fixed a widespread Windows font registry corruption bug (`TypeError: expected str, bytes or os.PathLike object, not int` in `pygame.sysfont.initsysfonts_win32`) by directly probing standard system font paths (`msyh.ttc`, `simhei.ttf`, `arial.ttf`) with automatic default fallbacks.
3. **Advanced Debouncing for Real-Time HCI:**
   To prevent gesture recognition jitter from triggering premature moves in live webcam play, `a3_game_gui.py` and `a3_advGame.py` implement:
   - A 6-frame rolling majority voting queue.
   - Confidence thresholding ($\ge 35\%$).
   - Dual-space confirmation or 1.5-second dwell auto-selection.
   - Dynamic landmark overlay drawn on top of the live video feed.

---

## 👥 Authors & Academic Declaration

**University of East Anglia | CMP-6058A / CMP-5058A Artificial Intelligence**  
**Group C01:**
- Student ID: `100564842`
- Student ID: `100567845`
- Student ID: `100567853`
- Student ID: `100565862`

*This project is submitted in partial fulfillment of the requirements for Coursework 1. All code and datasets were created and verified by group members in adherence to UEA academic integrity regulations.*
