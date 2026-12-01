#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

Task 8: Deploying the Trained Classifiers in a Human-Computer Interface (HCI)
The workflow follows the requirements on page 12 of the coursework brief.
1. Extend the game loop from a3_game.py.
2. Keep the best trained model (best_model.pkl) loaded throughout the match.
3. Use get_move() to obtain moves from the chosen input source.
      - Load a stored test image for offline recognition.
      - Capture a live webcam frame with Enter or Space.
4. Extract 21 landmarks with MediaPipe and apply the same normalisation as in Task 6.
5. Predict an ASL letter (A-Z) and map it to a board cell or the concession move Z.
6. Enforce the illegal-move rule in Section 3.3.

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
    Convert a gesture photo or webcam frame into a Hinger move.
    Keep the classifier in memory for interactive use.
    """
    def __init__(self, model_path=MODEL_PKL_PATH, landmark_model_path=LANDMARK_MODEL_PATH):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Trained classifier not found: {model_path}. Run Task 7 (training_and_optimisation.py) first.")
        if not os.path.exists(landmark_model_path):
            raise FileNotFoundError(f"MediaPipe hand landmark model not found: {landmark_model_path}")

        print(f"[+] Loading the best classifier from Task 7...")
        try:
            import numpy._core  # noqa: F401
        except ImportError:
            import numpy.core as _np_core
            sys.modules["numpy._core"] = _np_core
            sys.modules["numpy._core.multiarray"] = _np_core.multiarray
        with open(model_path, 'rb') as f:
            data = pickle.load(f)
            self.model_name = data["model_name"]
            self.model = data["model"]
            self.classes = data["classes"]
            self.reported_acc = data.get("accuracy", 0.0)

        print(f"  [OK] Loaded {self.model_name} (test accuracy: {self.reported_acc:.2%})")

        # 初始化 MediaPipe HandLandmarker
        base_options = python.BaseOptions(model_asset_path=landmark_model_path)
        options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
        self.detector = vision.HandLandmarker.create_from_options(options)

    def extract_and_normalize(self, mp_image):
        """
        Extract 21 landmarks from an mp.Image and apply the Task 6 normalisation.
        """
        result = self.detector.detect(mp_image)
        if not result.hand_landmarks:
            return None, "No hand landmarks detected"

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
        return feat_vector, "Success"

    def predict_letter(self, feat_vector):
        """
        Predict the letter using the loaded classifier.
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
        Recognise a move from an image. Paths may contain spaces and Unicode characters.
        """
        image_path = image_path.strip('"\' ')
        if not os.path.exists(image_path):
            print(f"[!] Image file not found: {image_path}")
            return None

        try:
            # 解决 Windows 路径中包含中文字符 (如 UEA相关) 时 MediaPipe C++ create_from_file 报错的问题
            if HAS_CV2:
                img_bytes = np.fromfile(image_path, dtype=np.uint8)
                bgr = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)
                if bgr is None:
                    print(f"[!] Could not decode image: {image_path}")
                    return None
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            else:
                mp_img = mp.Image.create_from_file(image_path)

            feat, msg = self.extract_and_normalize(mp_img)
            if feat is None:
                print(f"[!] Recognition failed: {msg}")
                return None
            letter, conf = self.predict_letter(feat)
            conf_str = f" (confidence: {conf:.1%})" if conf is not None else ""
            print(f"  [Gesture recognition] {os.path.basename(image_path)}: {letter}{conf_str}")
            return letter
        except Exception as e:
            print(f"[!] Could not process image: {e}")
            return None

    def get_move_from_camera(self):
        """
        Capture a webcam frame for gesture recognition when the player presses Enter or Space.
        """
        if not HAS_CV2:
            print("[!] Webcam input requires opencv-python. Use image input instead.")
            return None

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("[!] Could not open the webcam. Check its connection and permissions.")
            return None

        print("\n>>> Webcam started.")
        print("  Make an ASL gesture in front of the camera.")
        print("  [Space / Enter] Capture the frame and recognise the move")
        print("  [Esc / Q] Cancel webcam input")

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
                        print(f"\n[Webcam capture] Recognised letter: {confirmed_letter}{conf_str}")
                        break
                else:
                    print("[!] No hand detected. Adjust your gesture and try again.")
            elif key in [27, ord('q'), ord('Q')]:  # ESC or Q
                print("[!] Webcam input cancelled.")
                break

        cap.release()
        cv2.destroyAllWindows()
        return confirmed_letter


def get_move(recognizer, state):
    """
    Obtain a player's move as required on page 12 of the coursework brief.
    Accept a stored image, webcam capture or direct keyboard input.
    """
    print("\n" + "=" * 45)
    print("Choose how to enter your move:")
    print("  [1] Load a gesture image (e.g. dataset/A/100564842_A_1.jpg)")
    print("  [2] Capture a webcam gesture with Space or Enter")
    print("  [3] Type a letter (A-Y, or Z to concede)")
    print("=" * 45)

    choice = input("Select 1, 2 or 3 (default 1): ").strip()
    if not choice:
        choice = "1"

    while True:
        if choice == "1":
            img_path = input("Enter an image path, or press Enter for a random sample: ").strip().strip('"\' ')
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
                    print(f"  Selected a test image for active cell {target_l}: {img_path}")
                else:
                    img_path = "dataset/A/100564842_A_1.jpg"

            letter = recognizer.get_move_from_image(img_path)
            if letter is not None:
                return letter
            print("[!] Could not read the image or recognise a gesture. Choose an input method again.")
            choice = input("Select an option (1 image / 2 webcam / 3 keyboard): ").strip()

        elif choice == "2":
            letter = recognizer.get_move_from_camera()
            if letter is not None:
                return letter
            print("[!] The webcam did not capture a valid gesture. Choose an input method again.")
            choice = input("Select an option (1 image / 2 webcam / 3 keyboard): ").strip()

        elif choice == "3":
            letter = input("Enter a move (A-Y) or Z to concede: ").strip().upper()
            if letter:
                return letter
        else:
            choice = input("Select a valid option (1 image / 2 webcam / 3 keyboard): ").strip()


def play(state, agentA, agentB):
    """
    Run a complete Hinger match with the Task 8 gesture interface.
    """
    recognizer = GestureMoveRecognizer()

    players = {
        'A': {'agent': agentA, 'name': agentA.name if agentA else "Human_A (Gesture HCI)", 'score': 100},
        'B': {'agent': agentB, 'name': agentB.name if agentB else "Human_B (Gesture HCI)", 'score': 100}
    }

    current_turn = 'A'

    print("\n=======================================================")
    print("         Hinger with ASL gesture controls (Task 8)")
    print("=======================================================")
    print(state)

    while True:
        # 检查是否还有棋子
        active_cells = sum(sum(row) for row in state.grid)
        if active_cells == 0:
            print("\nThe board is empty. The match is over.")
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
            print(f"\n>> {curr['name']}'s turn (score: {curr['score']})")
            action = get_move(recognizer, state)
            if action is None:
                action = 'INVALID'
        else:
            # 智能 AI 回合
            print(f"\n* AI {curr['name']} is thinking (score: {curr['score']})...")
            time.sleep(0.8)
            action = curr['agent'].next_move(state)
            if action is None:
                action = 'Z'
            print(f"AI chose {action}")

        # ---------------- 判定与计分 ----------------
        # 1. Section 3.3 非法移动判定
        if action not in valid_moves:
            print(f"\nIllegal move: '{action}' is unavailable on the current board.")
            print(f"Illegal move forfeits the match under Section 3.3. Winner: {opp['name']}")
            return opp['name']

        # 2. Z 认输动作
        if action == 'Z':
            print(f"\n{curr['name']} played Z and conceded.")
            print(f"Winner: {opp['name']} (final score: {opp['score']})")
            return (opp['score'], opp['name'])

        # 3. 正常落子扣分与 Hinger 奖励
        cost, bonus = state.move(action)
        curr['score'] = curr['score'] - cost + bonus

        print(f"Move {action}: neighbour cost -{cost}, hinger bonus +{bonus}")
        print(f"Score: {players['A']['name']} [{players['A']['score']}] : [{players['B']['score']}] {players['B']['name']}")
        print("-" * 35)
        print(state)

        # 切换回合
        current_turn = opp_turn

    # 游戏终局正常结算
    score_a = players['A']['score']
    score_b = players['B']['score']
    print("\n" + "=" * 50)
    print(f"Final scores:")
    print(f"  {players['A']['name']}: {score_a} points")
    print(f"  {players['B']['name']}: {score_b} points")

    if score_a > score_b:
        print(f"[*] Winner: {players['A']['name']}")
        return (score_a, players['A']['name'])
    elif score_b > score_a:
        print(f"[*] Winner: {players['B']['name']}")
        return (score_b, players['B']['name'])
    else:
        print("[=] The match ends in a draw.")
        return None


def tester():
    """
    Run the Task 8 tests for image recognition and move execution.
    """
    print("=== Running the Task 8 a3_advGame tests ===")
    
    # 1. 验证模型加载与单张静态图片离线手势识别
    recognizer = GestureMoveRecognizer()
    test_img = "dataset/A/100564842_A_1.jpg"
    if os.path.exists(test_img):
        res = recognizer.get_move_from_image(test_img)
        print(f"  Test image {test_img}: recognised {res} (expected 'A')")
        assert res == 'A', f"Expected to recognise A, got {res}"
        print("  [OK] Offline gesture recognition test passed.")

    # 2. 模拟 1 回合游戏状态转移
    grid = [
        [1, 1, 0, 0, 1],
        [1, 1, 0, 0, 0],
        [0, 0, 1, 1, 1],
        [0, 0, 0, 1, 1],
        [0, 0, 0, 0, 1]
    ]
    st = State(grid)
    print("  Starting board:")
    print(st)
    
    # 模拟手势落子 Y
    cost, bonus = st.move('Y')
    print(f"  Simulated move Y: cost {cost}, bonus {bonus}")
    assert st.grid[4][4] == 0, "The counter at Y should have been removed"
    print("  [OK] a3_advGame tests passed.\n")


if __name__ == "__main__":
    print("\n" + "=" * 55)
    print("      UEA CMP-6058A AI Coursework 1 - Task 8 HCI")
    print("             Hinger ASL Gesture Interface")
    print("=" * 55)
    print("Choose a mode:")
    print("  [1] Play against the AI using ASL gestures")
    print("  [2] Run the automated Task 8 tests")
    print("=" * 55)

    mode = "1"
    if len(sys.argv) > 1:
        if sys.argv[1] == "--test":
            mode = "2"
        elif sys.argv[1] == "--play":
            mode = "1"
    else:
        try:
            choice = input("Select 1 or 2 (default 1): ").strip()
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
