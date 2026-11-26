# Group C01 组内项目导读手册（给组员看的 README）

> **说明**：这份文档是**专门写给咱们 C01 组员内部看的**（画海报、准备 Week 12 口试 Viva、互相接手代码用）。根目录原来的 `README.md` 是面向老师的正式版，这里先不动它。
>
> **小组成员**：`100564842`, `100567845`, `100567853`, `100565862`（Coursework 001: CMP-6058A Artificial Intelligence）

---

## 一、全局一张图看懂：项目怎么串起来的？

整个项目其实就是**两条独立的主线**，最后在 **Task 8** 汇合到一起：

* **左路（Task 1–3）**：写一个会自己算最优落子的 **Hinger 棋盘游戏 + AI 对手**。
* **右路（Task 4–7）**：用咱们拍的 ASL 手势照片，训练一个能认出 A–Z 字母的 **手势识别分类器**。
* **合体（Task 8）**：玩家对着摄像头（或传图片）比手势 $\to$ 右路模型认出字母 $\to$ 扔进左路游戏里当成落子！

```mermaid
flowchart TD
    subgraph L["左路：Hinger 博弈与对抗搜索线 (Task 1-3)"]
        A1["a1_state.py<br/>Task 1: 棋盘状态与物理规则"]
        A2["a2_agent.py<br/>Task 2 & 2*: Minimax / Alpha-Beta / MCTS"]
        A3["a3_game.py<br/>Task 3: 命令行基础裁判循环"]
        A1 --> A2
        A1 --> A3
        A2 --> A3
    end

    subgraph R["右路：手势识别与机器学习线 (Task 4-7)"]
        DATA["dataset/<br/>Task 4: 1040张原始手势图 (A-Z)"]
        MP["hand_landmarker.task<br/>(Google 官方预训练骨骼权重)"]
        T5["extract_features.py<br/>Task 5: 提取21个3D关节点"]
        CSV1["asl_features.csv<br/>(原始63维特征)"]
        T6["data_preprocessing.py<br/>Task 6: 清洗 + 平移/尺度归一化 + PCA"]
        CSV2["asl_features_cleaned.csv<br/>(清洗归一化后的63维特征)"]
        KNN["knn.py<br/>Task 7: 纯手写零依赖 k-NN"]
        T7["training_and_optimisation.py<br/>Task 7: 5折CV调参 + 三模型对比"]
        PKL["best_model.pkl<br/>(最优分类器: SVM RBF)"]
        FIG["figures/*.png<br/>(7张实验图表 -> 供 Task 9 海报)"]

        DATA --> T5
        MP --> T5
        T5 --> CSV1
        CSV1 --> T6
        T6 --> CSV2
        T6 --> FIG
        CSV2 --> T7
        KNN --> T7
        T7 --> PKL
        T7 --> FIG
    end

    subgraph H["最终合流：人机手势交互对弈 (Task 8)"]
        ADV["a3_advGame.py<br/>Task 8 官方命令行 HCI 版本"]
        GUI["a3_game_gui.py<br/>Task 3 & 8* 高颜值 Pygame GUI"]
        LOG["match_history/MatchHistory_*.txt<br/>(对局复盘日志)"]

        A1 --> ADV
        A2 --> ADV
        PKL --> ADV
        MP --> ADV

        A1 --> GUI
        A2 --> GUI
        PKL --> GUI
        MP --> GUI
        GUI --> LOG
    end
```

---

## 二、哪些是咱们自己写的 `.py`？哪些是数据/模型/产物？

### 1. 咱们自己写的 `.py` 文件（共 **9 个**）

> 注：原来有 10 个 `.py`，后来把带空格不规范的 `a2_agent higher.py` 里面的 MCTS 完整合并进了 `a2_agent.py`，所以现在清爽统一为 **9 个核心源码文件**。

| 序号 | 文件名 | 对应任务 | 大致行数 | 一句话定位 |
| :-: | :--- | :--- | :-: | :--- |
| 1 | `a1_state.py` | Task 1 | ~195 行 | 棋盘本身：存 5×5 格子、算连通块、算 Hinger 割点、执行落子算分 |
| 2 | `a2_agent.py` | Task 2 & 2* | ~305 行 | AI 大脑：支持 Minimax、Alpha-Beta 剪枝、拔高版 MCTS 三种思考模式 |
| 3 | `a3_game.py` | Task 3 | ~160 行 | 命令行裁判：管回合交替、检查非法落子直接判负、终局比分数 |
| 4 | `extract_features.py` | Task 5 | ~105 行 | 特征提取器：调 MediaPipe 把 1040 张照片变成 63 维数字坐标 |
| 5 | `data_preprocessing.py` | Task 6 | ~208 行 | 数据清洗机：删全 0 废图、做手腕平移+手掌缩放归一化、画 EDA 和 PCA 图 |
| 6 | `knn.py` | Task 7 | ~107 行 | 纯手写 k-NN：不调任何第三方库，纯原生 Python 写的分类器 |
| 7 | `training_and_optimisation.py` | Task 7 | ~401 行 | 训练评测台：5 折交叉验证调优 k-NN / 决策树 / SVM，选出最优模型导出 |
| 8 | `a3_advGame.py` | Task 8 | ~446 行 | 官方 HCI 对战：把 `best_model.pkl` 接入游戏循环，支持传图片/开摄像头比手势下棋 |
| 9 | `a3_game_gui.py` | Task 3 & 8* | ~1031 行 | 拔高展示 GUI：Pygame 可视化界面 + 实时摄像头画中画 + 悬停蓄力防误触落子 |

### 2. 非 `.py` 文件从哪来、谁调用它？（最容易搞混的部分）

| 文件 / 文件夹 | 来源（自己建 / 下载 / 代码生成） | 谁生成了它？ | 谁会读取/调用它？ |
| :--- | :--- | :--- | :--- |
| `dataset/` | **全组采集** | Task 4 拍照整理（A–Z 共 1040 张） | `extract_features.py`（批量提特征）；`a3_advGame.py`（离线测单张图） |
| `hand_landmarker.task` | **外部官方下载**（Google MediaPipe 预训练手部骨骼权重） | 非咱们代码生成 | `extract_features.py`、`a3_advGame.py`、`a3_game_gui.py` |
| `asl_features.csv` | **代码生成** | `extract_features.py` | `data_preprocessing.py` |
| `asl_features_cleaned.csv` | **代码生成** | `data_preprocessing.py` | `training_and_optimisation.py` |
| `best_model.pkl` | **代码生成**（含最优模型 SVM RBF 及类别/准确率字典） | `training_and_optimisation.py` | `a3_advGame.py`、`a3_game_gui.py` |
| `figures/*.png`（7 张） | **代码生成** | `data_preprocessing.py`（2 张）<br>`training_and_optimisation.py`（5 张） | **Task 9 学术海报**直接贴图使用 |
| `match_history/` | **运行自动生成**（已写进 `.gitignore`，不传 GitHub） | `a3_game_gui.py`（对局结束保存战报） | 复盘查看 |
| `docs/` | **课程官方文件** | 课程作业 Brief 与 Appendix PDF | 核对评分标准 |
| `requirements.txt` | **环境配置清单** | 手动维护（注意 `numpy<2` 是 MediaPipe 兼容硬要求） | `pip install -r requirements.txt` |

---

## 三、9 个自写 `.py` 文件逐一拆解（作用 + 依赖 + 产物 + 知识点）

### 阶段 A：博弈与对抗搜索（Task 1–3）

#### 1. `a1_state.py`（Task 1：游戏状态类 `State`）
* **大致作用**：定义 5×5 棋盘与 Hinger 游戏全部物理规则（字母 `A–Y` 映射为坐标、数连通块、找 Hinger 割点、落子扣分/加分、生成所有下一步合法棋盘）。
* **依赖（输入）**：无外部文件，纯 Python 原生实现。
* **产物（输出）**：无输出文件；作为基础模块被 `a2_agent.py`、`a3_game.py`、`a3_advGame.py`、`a3_game_gui.py` 导入。
* **核心知识点**：
  * **状态空间表示（State Space Representation）** & 二维矩阵深拷贝（防止模拟落子污染原棋盘）
  * **图论 8-邻域连通分量（Connected Components）**：`numRegions()` 使用显式栈 `stack` 实现 **DFS（深度优先搜索）**
  * **割点判定（Articulation Point / Hinger）**：`numHingers()` 与 `move()` 模拟移除棋子后判断连通区域数是否严格增加（增加则获 `+100` 奖励，扣分为周围 8 邻居存活数）
  * **Python 生成器（Generator `yield`）**：`successors()` 按需生成后继状态

#### 2. `a2_agent.py`（Task 2 & 2*：博弈智能体 `Agent` + `MCTSNode`）
* **大致作用**：AI 下棋决策大脑，输入当前 `State` 返回最佳落子字母。支持 `modes = ['minimax', 'alphabeta', 'mcts']`，默认使用 `alphabeta`。
* **依赖（输入）**：导入 `a1_state.State`；使用标准库 `math`, `random`, `time`。
* **产物（输出）**：无输出文件；直接运行会在终端打印三大算法的决策结果与耗时对比（Alpha-Beta 比纯 Minimax 提速数倍）；被 `a3_game.py`、`a3_advGame.py`、`a3_game_gui.py` 导入。
* **核心知识点**：
  * **对抗搜索（Adversarial Search）**：零和博弈思想下的 **Minimax（极小极大搜索）**，受限深度 `search_depth = 3`
  * **启发式评估函数（Heuristic Evaluation）**：`evaluate()` 以盘面剩余 Hinger 数 × 50 估算局面优劣
  * **Alpha-Beta 剪枝（Alpha-Beta Pruning）**：维护上下界 $(\alpha, \beta)$，满足 $\beta \le \alpha$ 即刻剪枝，结果与 Minimax 数学等价但大幅提速
  * **动作预排序（Move Ordering）**：在顶层先按即时净收益 `bonus - cost` 降序排列动作，进一步放大剪枝效率
  * **拔高拓展 — 蒙特卡洛树搜索（MCTS）**：`MCTSNode` + 四大阶段（**Selection 选择**靠 **UCB1** 权衡利用与探索 $\to$ **Expansion 扩展** $\to$ **Simulation 启发式 Rollout 推演** $\to$ **Backpropagation 反向回溯**）

#### 3. `a3_game.py`（Task 3：标准控制台裁判 `play`）
* **大致作用**：驱动双人/人机/机机完整对局循环，双方初始 100 分，轮流落子并按 Section 3.3 规则裁决胜负。
* **依赖（输入）**：导入 `a1_state.State`、`a2_agent.Agent`；标准库 `time`。
* **产物（输出）**：无文件产物（终端实时打印棋盘与比分，最终返回 `(score, winner_name)` / 违规判负返回对手名 / 平局返回 `None`）。
* **核心知识点**：
  * **博弈主循环架构**：回合交替（`curr` / `opp` 身份切换）、棋盘清空终局检测
  * **严格规则裁决（Section 3.3）**：输入合法性校验（落子在空格或非法字符直接判负；输入 `Z` 判定认输）

---

### 阶段 B：视觉特征提取与数据预处理（Task 5–6）

#### 4. `extract_features.py`（Task 5：手势骨骼特征提取）
* **大致作用**：批量遍历 `dataset/A/` 到 `dataset/Z/` 全部手势图片，调用 MediaPipe 提取每只手 21 个三维关键点 $(x, y, z)$ 拼成 63 维向量。若某张图没检出手，填 63 个 `0.0` 留待下一步清洗。
* **依赖（输入）**：
  * 数据目录：`dataset/`（A–Z 图片）
  * 预训练权重：`hand_landmarker.task`
  * 第三方库：`mediapipe`
* **产物（输出）**：`asl_features.csv`（64 列：`x_0 ~ z_20` + `label`）。
* **核心知识点**：
  * **计算机视觉特征提取（Feature Extraction）**：用 63 维结构化骨骼坐标替代高维原始像素（$256\times256\times3$），去除背景与光照噪声
  * **单手约束（`num_hands=1`）**与**缺失值标记策略**（漏检填全 0）

#### 5. `data_preprocessing.py`（Task 6：数据清洗、几何归一化与 PCA）
* **大致作用**：对原始 63 维特征做 EDA 统计、剔除全 0 漏检噪声、执行平移+尺度不变性变换、并做 PCA 2D 聚类可视化。
* **依赖（输入）**：`asl_features.csv`；库：`numpy`, `pandas`, `matplotlib`, `scikit-learn (PCA)`。
* **产物（输出）**：
  * `asl_features_cleaned.csv`（清洗并归一化后的高质量 63 维特征矩阵）
  * `figures/eda_class_distribution.png`（26 字母样本数均衡柱状图）
  * `figures/pca_asl_clusters.png`（63 维压到 2 维的 PCA 聚类散点图）
* **核心知识点**：
  * **探索性数据分析（EDA）**：检验类别平衡度（Class Balance）
  * **噪声过滤**：向量化布尔掩码剔除全 0 失效样本
  * **几何不变性（Geometric Invariance）**：
    * **平移不变性**：所有点减去手腕 Landmark 0，令手腕恒在原点 $(0, 0, 0)$
    * **尺度不变性**：除以手腕 (0) 到中指掌指关节 MCP (9) 的欧氏距离，消除手距摄像头远近的影响
    * **防数据泄漏（No Data Leakage）**：因为是单样本独立几何归一化（不依赖全局均值/方差），测试集与实时摄像头推理可直接复用同一公式
  * **主成分分析（PCA）**：用于高维特征空间的 2D 降维可视化与可分性验证（训练仍保留全 63 维）

---

### 阶段 C：监督学习建模与超参数优化（Task 7）

#### 6. `knn.py`（Task 7：纯手写 k-NN 分类器）
* **大致作用**：严格满足作业要求——**只用 Python 原生标准库**（`math`, `collections.Counter`）从零实现 `KNN` 类，并对齐 scikit-learn 的 `fit / predict / score` 接口。
* **依赖（输入）**：**零第三方库**，仅标准库 `math`, `collections`。
* **产物（输出）**：无文件产物；被 `training_and_optimisation.py` 导入使用。
* **核心知识点**：
  * **惰性学习（Lazy Learning）**：`fit()` 只存训练样本，推理时计算全量距离
  * **距离度量（Distance Metrics）**：支持欧氏距离（$L_2$ 范数 `euclidean`）与曼哈顿距离（$L_1$ 范数 `manhattan`）
  * **多数表决（Majority Voting）**：取最近的 $k$ 个邻居投票决定预测字母

#### 7. `training_and_optimisation.py`（Task 7：训练、5 折交叉验证调优与模型导出）
* **大致作用**：划分 80% 训练集 / 20% 测试集，横向对比 **手写 k-NN**、**决策树（Decision Tree）**、**支持向量机（SVM RBF）** 在默认参数 vs 5 折交叉验证调参后的表现，自动挑出准确率最高的模型打包保存。
* **依赖（输入）**：
  * 数据：`asl_features_cleaned.csv`
  * 自写模块：`knn.KNN`
  * 第三方库：`numpy`, `pandas`, `matplotlib`, `scikit-learn`（`StratifiedKFold`, `train_test_split`, `DecisionTreeClassifier`, `SVC`, 评估指标）
* **产物（输出）**：
  * `best_model.pkl`（Pickle 字典，保存最优模型 `SVM (RBF)`、类别列表、测试集准确率及归一化标记）
  * 5 张高分实验图（存于 `figures/`）：
    * `hyperparam_tuning_knn.png`（k-NN 调参曲线：$k \in \{1,3,5,7,9\}$ × Euclidean/Manhattan）
    * `hyperparam_tuning_dt.png`（决策树调参曲线：`max_depth` × `min_samples_split`）
    * `hyperparam_tuning_svm.png`（SVM 调参曲线：惩罚系数 $C$ × `gamma`）
    * `model_comparison_bar.png`（3 个模型 Default vs Tuned 的 Accuracy & Sensitivity 对比柱状图）
    * `confusion_matrix_best_model.png`（最优模型在 26 字母测试集上的混淆矩阵热力图）
* **核心知识点**：
  * **分层抽样（Stratified Split & Stratified 5-Fold Cross-Validation）**：保证每一折和训练/测试集中 26 个字母比例均匀
  * **超参数网格寻优（Hyperparameter Tuning）**与 **Default vs Tuned 对照实验**
  * **三种监督分类器原理对比**：非参数近邻法（k-NN）、轴对齐划分树（Decision Tree）、核方法最大间隔超平面（SVM with RBF Kernel）
  * **多分类评估指标**：Accuracy、Macro Sensitivity（宏平均召回率）、OvR Macro ROC-AUC、Confusion Matrix（混淆矩阵）
  * **模型持久化（Serialization）**：`pickle` 导出驻留模型供部署使用

---

### 阶段 D：人机交互部署与可视化客户端（Task 8 & 拔高）

#### 8. `a3_advGame.py`（Task 8：官方命令行手势交互版）
* **大致作用**：按作业 Page 12 要求实现的 HCI 主程序。启动时把 `best_model.pkl` 一次性载入内存（`GestureMoveRecognizer`），通过核心函数 `get_move()` 让玩家选 **[1] 读本地手势图 / [2] 开摄像头按空格抓拍 / [3] 键盘输入**，把识别到的字母实时喂给游戏循环。
* **依赖（输入）**：
  * 自写模块：`a1_state.State`、`a2_agent.Agent`
  * 模型文件：`best_model.pkl`、`hand_landmarker.task`
  * 可选数据：`dataset/`（离线测试图片）
  * 第三方库：`mediapipe`, `opencv-python (cv2)`, `numpy`
* **产物（输出）**：无持久文件（终端输出实时识别置信度、棋盘与比分；自带 `--test` 单元测试模式）。
* **核心知识点**：
  * **模型部署与内存驻留**：避免每回合重复加载 `.pkl` 带来延迟
  * **训练-推理预处理一致性（Training-Serving Skew 防护）**：`extract_and_normalize()` 严格复现 Task 6 的手腕平移 + 中指根尺度缩放；摄像头识别采用**原始未镜像帧**对齐训练集视角，显示采用镜像画面符合直觉
  * **工程健壮性**：`np.fromfile` + `cv2.imdecode` 兼容 Windows 中文路径；输入失败重试循环防止误判负

#### 9. `a3_game_gui.py`（Task 3 & 8*：高颜值 Pygame 可视化界面）
* **大致作用**：面向现场展示与海报截图的现代暗黑风 GUI 客户端。支持人机 / 机机 / 双人模式、切换 AI 策略（Minimax / Alpha-Beta / MCTS）、鼠标点击或摄像头实时手势落子、超时判负与战报导出。
* **依赖（输入）**：
  * 自写模块：`a1_state.State`、`a2_agent.Agent`
  * 模型文件：`best_model.pkl`、`hand_landmarker.task`
  * 第三方库：`pygame`, `mediapipe`, `opencv-python`, `numpy`
* **产物（输出）**：每局结束自动在 `match_history/` 下生成 `MatchHistory_<时间戳>.txt` 对局复盘日志。
* **核心知识点**：
  * **异步多线程解耦（Multithreading）**：摄像头视觉推理（`_camera_worker`）与 AI 博弈搜索（`_ai_worker`）全部放在后台线程，保证 Pygame 主界面稳定 60 FPS 不卡顿
  * **HCI 防误触防抖设计**：滑动窗口多数投票平滑（`deque(maxlen=6)`）+ 悬停蓄力确认机制（Dwell Time，持续比同一手势读条满才落子）
  * **优雅降级（Graceful Degradation）**：无摄像头或未装 MediaPipe 时自动退化为纯键鼠模式不崩溃

---

## 四、给组员的实操速查

### 1. 环境配置与从头复现顺序

```bash
# 1. 安装依赖（Python 3.10–3.12，注意 numpy 必须 <2.0）
pip install -r requirements.txt

# 2. 按数据流顺序依次运行（如果仓库里已有 csv 和 pkl，可直接跳到第 5 步）
python extract_features.py           # 生成 asl_features.csv
python data_preprocessing.py         # 生成 asl_features_cleaned.csv + 2 张 EDA/PCA 图
python training_and_optimisation.py  # 生成 best_model.pkl + 5 张训练评测图

# 3. 运行单独模块测试
python a1_state.py                   # 测试棋盘与 Hinger 规则
python a2_agent.py                   # 对比 Minimax / Alpha-Beta / MCTS 耗时
python knn.py                        # 测试纯手写 k-NN

# 4. 启动游戏（三种形态）
python a3_game.py                    # Task 3 基础命令行对战
python a3_advGame.py                 # Task 8 官方手势 HCI 命令行对战
python a3_game_gui.py                # 拔高版 Pygame 图形界面 + 实时摄像头对战
```

### 2. 画海报（Task 9）图表素材速查表

所有实验图均已导出在 `figures/` 目录下，画海报的同学可直接挑选最有说服力的 3–4 张：

| 图片文件名 | 生成脚本 | 展示内容（适合放海报哪一栏） |
| :--- | :--- | :--- |
| `eda_class_distribution.png` | `data_preprocessing.py` | 26 类样本均衡分布（放 **Dataset & Preprocessing**） |
| `pca_asl_clusters.png` | `data_preprocessing.py` | 归一化后 2D PCA 聚类分布（放 **Feature Engineering**） |
| `hyperparam_tuning_knn.png` | `training_and_optimisation.py` | 手写 k-NN 5 折 CV 调参曲线（放 **Optimisation**） |
| `hyperparam_tuning_dt.png` | `training_and_optimisation.py` | 决策树深度/分裂阈值调参曲线（放 **Optimisation**） |
| `hyperparam_tuning_svm.png` | `training_and_optimisation.py` | SVM (RBF) 正则化 $C$ 与 $\gamma$ 调参曲线（放 **Optimisation**） |
| `model_comparison_bar.png` | `training_and_optimisation.py` | 三大分类器 Default vs Tuned 横向对比（**必放 Results**） |
| `confusion_matrix_best_model.png` | `training_and_optimisation.py` | 最优模型 26×26 混淆矩阵热力图（**必放 Results**） |

---

## 五、冲刺待办清单（TODO List | 截止：2026 年 12 月 7 日 15:00）

- [ ] **TODO 1：打磨根目录 `README.md`**
  - 精简润色成更自然、团队亲手写的风格，核对运行命令与最新实验数据；
  - **必补项（简报 Page 17 AMBER 政策）**：写明规范的 *AI Usage Declaration*（说明仅用 AI 辅助写代码、Debug 与学习，口试全程独立完成）。
- [ ] **TODO 2：制作 Task 9 学术海报（`C01.pdf`）**
  - 用 **MS PowerPoint**（推荐学校 OneDrive / Office 365 在线协同）新建 **A1 尺寸**页面；
  - 仅总结 **Part 2**（采集 $\to$ 特征提取/清洗归一化 $\to$ 监督学习对比 $\to$ Task 8 手势 HCI 部署）；
  - 正文 $\le 450$ 词，遵循官方字号参考，导出为 `C01.pdf`（$\le 10\text{MB}$）。
- [ ] **TODO 3：制作 Week 12 口试 PPT（Presentation Slides）并过一遍答辩分工**
  - 覆盖 Part 1（Hinger 状态/搜索/裁判）+ Part 2（ASL 识别与实机演示）；
  - 确认 4 人分工与打包清单（`C01_code.zip` + `dataset` + `C01.pdf` + PPT，确认 Blackboard 是否需要每人各自提交）。

