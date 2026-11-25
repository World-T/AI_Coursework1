#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

Task 8: Deploying the Trained Classifiers in a Human-Computer Interface (HCI)
课程作业规范 Page 12 严格要求：
1. 继承并扩展 a3_game.py 的游戏循环逻辑。
2. 保持训练好的最优模型 (best_model.pkl) 驻留内存，无需每回合重复加载。
3. 实现核心方法 get_move(source):
   - 支持从本地磁盘加载测试图片 (stored test image) 进行离线手势识别
   - 支持从实时摄像头流 (live camera stream) 捕获手势画面 (按回车 RETURN 或空格键快照)
4. 将捕获的手势通过 MediaPipe 提取 21 个骨骼点，施加与 Task 6 严格一致的平移+尺度归一化
5. 输入驻留内存的模型预测出 ASL 字母 (A-Z)，自动映射为 Hinger 棋盘对应格子落子 (或特殊动作 Z)
6. 严格执行 Section 3.3 非法移动判决

@author: Group C01 (100564842, 100567845, 100567853, and 100565862)
@date:   21/10/2026
"""

import os
import sys
import time
import pickle
import numpy as np

# 导入游戏核心状态与代理
from a1_state import State
from a2_agent import Agent

# MediaPipe 依赖
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# OpenCV 实时摄像头依赖 (可选加载)
try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

MODEL_PKL_PATH = "best_model.pkl"
LANDMARK_MODEL_PATH = "hand_landmarker.task"

# Windows 控制台编码防护
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass


class GestureMoveRecognizer:
    """
    负责将手势图片/摄像头帧转换为 Hinger 棋盘动作的 HCI 识别控制器
    模型长驻内存，保障实时交互性能
    """
    def __init__(self, model_path=MODEL_PKL_PATH, landmark_model_path=LANDMARK_MODEL_PATH):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"找不到已训练的最优分类器模型: {model_path}，请先运行 Task 7 (training_and_optimisation.py)")
        if not os.path.exists(landmark_model_path):
            raise FileNotFoundError(f"找不到 MediaPipe 骨骼任务文件: {landmark_model_path}")

        print(f"[+] 正在将 Task 7 最优模型载入内存...")
        with open(model_path, 'rb') as f:
            data = pickle.load(f)
            self.model_name = data["model_name"]
            self.model = data["model"]
            self.classes = data["classes"]
            self.reported_acc = data.get("accuracy", 0.0)

        print(f"  [OK] 模型载入成功: 【{self.model_name}】(测试集准确率: {self.reported_acc:.2%})")

        # 初始化 MediaPipe HandLandmarker
        base_options = python.BaseOptions(model_asset_path=landmark_model_path)
        options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
        self.detector = vision.HandLandmarker.create_from_options(options)

    def extract_and_normalize(self, mp_image):
        """
        从 mp.Image 中提取 21 个骨骼点，并施加与 Task 6 严格一致的平移+尺度归一化
        """
        result = self.detector.detect(mp_image)
        if not result.hand_landmarks:
            return None, "未检测到手部骨骼"

        landmarks = result.hand_landmarks[0]
        # 转为 numpy 数组 (21, 3)
        coords = np.array([[lm.x, lm.y, lm.z] for lm in landmarks])

        # 1. 平移不变性: 手腕 Landmark 0 置于坐标原点
        wrist = coords[0]
        shifted = coords - wrist

        # 2. 尺度不变性: 以手腕到中指掌指关节 (MCP 9) 欧氏距离为基准
        palm_scale = np.linalg.norm(shifted[9])
        if palm_scale < 1e-6:
            palm_scale = np.max(np.linalg.norm(shifted, axis=1))
            if palm_scale < 1e-6:
                palm_scale = 1.0

        scaled = shifted / palm_scale
        feat_vector = scaled.reshape(1, 63)
        return feat_vector, "成功"

    def predict_letter(self, feat_vector):
        """
        使用内存中的最优模型预测字母
        """
        pred = self.model.predict(feat_vector)[0]
        confidence = None
        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(feat_vector)[0]
            max_idx = np.argmax(probs)
            confidence = probs[max_idx]
        return pred, confidence

    def get_move_from_image(self, image_path):
        """
        从磁盘测试图片中读取手势并返回落子字母 (支持包含中文、空格的任意路径)
        """
        image_path = image_path.strip('"\' ')
        if not os.path.exists(image_path):
            print(f"[!] 找不到图片文件: {image_path}")
            return None

        try:
            # 解决 Windows 路径中包含中文字符 (如 UEA相关) 时 MediaPipe C++ create_from_file 报错的问题
            if HAS_CV2:
                img_bytes = np.fromfile(image_path, dtype=np.uint8)
                bgr = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)
                if bgr is None:
                    print(f"[!] 无法解码图片内容: {image_path}")
                    return None
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            else:
                mp_img = mp.Image.create_from_file(image_path)

            feat, msg = self.extract_and_normalize(mp_img)
            if feat is None:
                print(f"[!] 识别失败: {msg}")
                return None
            letter, conf = self.predict_letter(feat)
            conf_str = f" (置信度: {conf:.1%})" if conf is not None else ""
            print(f"  [AI 视觉手势识别] 图片: {os.path.basename(image_path)} -> 识别字母: 【 {letter} 】{conf_str}")
            return letter
        except Exception as e:
            print(f"[!] 读取处理图片出错: {e}")
            return None

    def get_move_from_camera(self):
        """
        调用电脑摄像头实时捕捉手势画面，按回车或空格键抓拍确认
        """
        if not HAS_CV2:
            print("[!] 系统未安装 opencv-python，无法开启摄像头，请使用图片输入模式。")
            return None

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("[!] 无法打开摄像头设备，请检查摄像头权限或连接。")
            return None

        print("\n>>> 摄像头已启动！")
        print("  操作说明: 面对摄像头做出 ASL 手势")
        print("  [空格键 / 回车键] 抓拍当前帧并识别落子")
        print("  [ESC 键 / Q 键] 取消摄像头输入")

        confirmed_letter = None

        while True:
            ret, raw_frame = cap.read()
            if not ret:
                break

            display_frame = cv2.flip(raw_frame, 1)
            h, w, _ = display_frame.shape

            # 在画面上绘制提示 HUD
            cv2.putText(display_frame, "ASL Gesture Input: Press SPACE/ENTER to Capture, Q to Exit",
                        (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # 关键修复: 对原始未镜像帧提取骨骼特征 (确保与训练集右手视角 100% 对齐)
            rgb_raw = cv2.cvtColor(raw_frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_raw)
            result = self.detector.detect(mp_img)

            if result.hand_landmarks:
                for lm in result.hand_landmarks[0]:
                    cx, cy = int((1.0 - lm.x) * w), int(lm.y * h)
                    cv2.circle(display_frame, (cx, cy), 4, (0, 255, 128), -1)
                cv2.putText(display_frame, "Hand Detected!", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            else:
                cv2.putText(display_frame, "Waiting for hand...", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            cv2.imshow("Hinger AI Gesture Input (Task 8 HCI)", display_frame)
            key = cv2.waitKey(20) & 0xFF

            if key in [13, 32]:  # ENTER or SPACE
                if result.hand_landmarks:
                    feat, _ = self.extract_and_normalize(mp_img)
                    if feat is not None:
                        confirmed_letter, conf = self.predict_letter(feat)
                        conf_str = f" ({conf:.1%})" if conf is not None else ""
                        print(f"\n[AI 摄像头快照] 识别到手势: 【 {confirmed_letter} 】{conf_str}")
                        break
                else:
                    print("[!] 当前帧未检测到清晰手势，请重新调整手势并按键！")
            elif key in [27, ord('q'), ord('Q')]:  # ESC or Q
                print("[!] 取消摄像头输入。")
                break

        cap.release()
        cv2.destroyAllWindows()
        return confirmed_letter


def get_move(recognizer, state):
    """
    课程规范 Page 12 要求实现的核心方法 get_move():
    支持用户选择输入来源 (图片 / 摄像头 / 键盘直投)，完成手势预测并映射为 Hinger 动作
    """
    print("\n" + "=" * 45)
    print("【请选择人类玩家动作输入方式】:")
    print("  [1] 输入本地测试手势图片路径 (如 dataset/A/100564842_A_1.jpg)")
    print("  [2] 启动实时摄像头手势识别 (按空格/回车抓拍)")
    print("  [3] 键盘直接输入字母 (A-Y 或 Z 认输)")
    print("=" * 45)

    choice = input("请输入选项 (1/2/3, 默认 1): ").strip()
    if not choice:
        choice = "1"

    while True:
        if choice == "1":
            img_path = input("请输入图片相对或绝对路径 (直接回车随机挑选测试图片): ").strip().strip('"\' ')
            if not img_path:
                # 自动挑选一个当前棋盘存在有效格子的样本
                import glob, random
                active_letters = []
                letters = ["ABCDE", "FGHIJ", "KLMNO", "PQRST", "UVWXY"]
                for r in range(5):
                    for c in range(5):
                        if state.grid[r][c] == 1:
                            active_letters.append(letters[r][c])
                target_l = random.choice(active_letters) if active_letters else 'A'
                cand_files = glob.glob(f"dataset/{target_l}/*.jpg")
                if cand_files:
                    img_path = random.choice(cand_files)
                    print(f"  -> 自动匹配棋盘活动格字母【{target_l}】测试图片: {img_path}")
                else:
                    img_path = "dataset/A/100564842_A_1.jpg"

            letter = recognizer.get_move_from_image(img_path)
            if letter is not None:
                return letter
            print("[!] 读取或识别失败，请重新选择输入方式。")
            choice = input("请重新输入选项 (1 图片 / 2 摄像头 / 3 键盘): ").strip()

        elif choice == "2":
            letter = recognizer.get_move_from_camera()
            if letter is not None:
                return letter
            print("[!] 摄像头未能获取有效手势，请重新选择输入方式。")
            choice = input("请重新输入选项 (1 图片 / 2 摄像头 / 3 键盘): ").strip()

        elif choice == "3":
            letter = input("请输入落子字母 (A-Y) 或 Z: ").strip().upper()
            if letter:
                return letter
        else:
            choice = input("请输入有效选项 (1 图片 / 2 摄像头 / 3 键盘): ").strip()


def play(state, agentA, agentB):
    """
    Task 8 完整人机交互游戏对战主循环 (基于 a3_game.py 深度扩展)
    """
    recognizer = GestureMoveRecognizer()

    players = {
        'A': {'agent': agentA, 'name': agentA.name if agentA else "Human_A (Gesture HCI)", 'score': 100},
        'B': {'agent': agentB, 'name': agentB.name if agentB else "Human_B (Gesture HCI)", 'score': 100}
    }

    current_turn = 'A'

    print("\n=======================================================")
    print("     欢迎进入 Hinger ASL 手势视觉交互对战系统 (Task 8) ")
    print("=======================================================")
    print(state)

    while True:
        # 检查是否还有棋子
        active_cells = sum(sum(row) for row in state.grid)
        if active_cells == 0:
            print("\n棋盘所有棋子已被全部移除，游戏结束！")
            break

        curr = players[current_turn]
        opp_turn = 'B' if current_turn == 'A' else 'A'
        opp = players[opp_turn]

        # 计算所有当前合法移动
        letters = ["ABCDE", "FGHIJ", "KLMNO", "PQRST", "UVWXY"]
        valid_moves = []
        for r in range(State.size):
            for c in range(State.size):
                if state.grid[r][c] == 1:
                    valid_moves.append(letters[r][c])
        valid_moves.append('Z')

        # ---------------- 获取玩家动作 ----------------
        if curr['agent'] is None:
            # 人类玩家回合: 通过手势识别系统获取动作
            print(f"\n>> 轮到人类玩家 {curr['name']} 了 (当前得分: {curr['score']})")
            action = get_move(recognizer, state)
            if action is None:
                action = 'INVALID'
        else:
            # 智能 AI 回合
            print(f"\n* AI {curr['name']} 正在思考最佳下子... (当前得分: {curr['score']})")
            time.sleep(0.8)
            action = curr['agent'].next_move(state)
            if action is None:
                action = 'Z'
            print(f"AI 决定落子: 【 {action} 】")

        # ---------------- 判定与计分 ----------------
        # 1. Section 3.3 非法移动判定
        if action not in valid_moves:
            print(f"\n⚠️ 非法移动！玩家输入/识别出的动作【'{action}'】不是当前棋盘的合法动作！")
            print(f"判决：根据 Section 3.3 规则，违规者直接判负！获胜者是: {opp['name']}")
            return opp['name']

        # 2. Z 认输动作
        if action == 'Z':
            print(f"\n*️ {curr['name']} 选择了 Z 动作，宣布认输！")
            print(f"获胜者是: {opp['name']} (最终得分: {opp['score']})")
            return (opp['score'], opp['name'])

        # 3. 正常落子扣分与 Hinger 奖励
        cost, bonus = state.move(action)
        curr['score'] = curr['score'] - cost + bonus

        print(f"落子【{action}】结算 -> 邻居消耗 Cost: -{cost}, Hinger 奖励: +{bonus}")
        print(f"最新比分: {players['A']['name']} [{players['A']['score']}] : [{players['B']['score']}] {players['B']['name']}")
        print("-" * 35)
        print(state)

        # 切换回合
        current_turn = opp_turn

    # 游戏终局正常结算
    score_a = players['A']['score']
    score_b = players['B']['score']
    print("\n" + "=" * 50)
    print(f"游戏终局最终比分:")
    print(f"  {players['A']['name']}: {score_a} 分")
    print(f"  {players['B']['name']}: {score_b} 分")

    if score_a > score_b:
        print(f"[*] 获胜者是: {players['A']['name']}！")
        return (score_a, players['A']['name'])
    elif score_b > score_a:
        print(f"[*] 获胜者是: {players['B']['name']}！")
        return (score_b, players['B']['name'])
    else:
        print("[=] 势均力敌，本局握手言和 (平局)！")
        return None


def tester():
    """
    Task 8 独立自动化单元测试
    """
    print("=== 开始执行 Task 8: a3_advGame 独立单元测试 ===")
    
    # 1. 验证模型加载与单张静态图片离线手势识别
    recognizer = GestureMoveRecognizer()
    test_img = "dataset/A/100564842_A_1.jpg"
    if os.path.exists(test_img):
        res = recognizer.get_move_from_image(test_img)
        print(f"  测试图片 {test_img} 识别结果: {res} (期望 'A')")
        assert res == 'A', f"识别错误，期望 A，实际得到 {res}"
        print("  [OK] 测试图片离线手势预测验证通过！")

    # 2. 模拟 1 回合游戏状态转移
    grid = [
        [1, 1, 0, 0, 1],
        [1, 1, 0, 0, 0],
        [0, 0, 1, 1, 1],
        [0, 0, 0, 1, 1],
        [0, 0, 0, 0, 1]
    ]
    st = State(grid)
    print("  初始棋盘:")
    print(st)
    
    # 模拟手势落子 Y
    cost, bonus = st.move('Y')
    print(f"  模拟落子 Y -> Cost: {cost}, Bonus: {bonus}")
    assert st.grid[4][4] == 0, "棋子 Y 应该被消除"
    print("  [OK] a3_advGame 核心逻辑单元测试 100% 通过！\n")


if __name__ == "__main__":
    print("\n" + "=" * 55)
    print("      UEA CMP-6058A AI Coursework 1 - Task 8 HCI")
    print("           Hinger ASL 手势视觉交互系统")
    print("=" * 55)
    print("请选择运行模式:")
    print("  [1] 启动人机手势对弈 (Human ASL HCI vs AI Agent)")
    print("  [2] 运行 Task 8 自动化单元测试 (Automated Tester)")
    print("=" * 55)

    mode = "1"
    if len(sys.argv) > 1:
        if sys.argv[1] == "--test":
            mode = "2"
        elif sys.argv[1] == "--play":
            mode = "1"
    else:
        try:
            choice = input("请输入选项 (1/2, 直接回车默认 1): ").strip()
            if choice in ["1", "2"]:
                mode = choice
        except (EOFError, KeyboardInterrupt):
            mode = "2"

    if mode == "2":
        tester()
    else:
        initial_grid = [
            [1, 1, 0, 0, 1],
            [1, 1, 0, 0, 0],
            [0, 0, 1, 1, 1],
            [0, 0, 0, 1, 1],
            [0, 0, 0, 0, 1]
        ]
        game_state = State(initial_grid)
        ai_agent = Agent("C01_AI")
        play(game_state, agentA=None, agentB=ai_agent)
