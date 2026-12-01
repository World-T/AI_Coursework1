#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

Task 3 & 8 Higher: Interactive Pygame Graphical User Interface (GUI) with ASL Gesture Control
- Resizable widescreen interface with high-DPI support on Windows.
- Configurable first player, AI strategy (MCTS, Alpha-Beta or Minimax), and turn limit.
- Five-by-five board with counters labelled A-Y and amber rings around hingers.
- Supported input methods:
    1. Webcam gestures with a live overlay of 21 MediaPipe hand landmarks.
    2. Press Space to lock the recognised letter, then press it again to confirm.
    3. Hold a steady gesture for 1.5 seconds to play the move automatically.
    4. Click a cell, type A-Y to move, or press Z to concede.
- Run AI search and gesture recognition in background threads to keep rendering responsive.
- Save the match history automatically.

@author: Group C01 (100564842, 100567845, 100567853, and 100565862) 
@date:   21/10/2026 
"""

import os
import sys
import time
import math
import pickle
import threading
import ctypes
import numpy as np
import pygame
from a1_state import State

# 启用 Windows 原生高 DPI 适配，防止 125%/150% 系统缩放导致窗口模糊或放大变形
try:
    if os.name == 'nt':
        ctypes.windll.user32.SetProcessDPIAware()
except Exception:
    pass

# OpenCV 摄像头依赖
try:
    import cv2
    HAS_CV2 = True
except ImportError:
    cv2 = None
    HAS_CV2 = False

# Google MediaPipe 手部骨骼依赖
try:
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    HAS_MEDIAPIPE = True
except ImportError:
    mp = None
    HAS_MEDIAPIPE = False

# 导入博弈智能体 Agent (已集成 Minimax, Alpha-Beta, 以及 MCTS)
from a2_agent import Agent

# ==================== 全局视觉与色彩配置 ====================
SCREEN_WIDTH = 1600
SCREEN_HEIGHT = 900
FPS = 60

# 界面配色
COLOR_BG = (15, 23, 42)          # 深蓝灰底色 #0f172a
COLOR_PANEL_BG = (30, 41, 59)    # 卡片面板底色 #1e293b
COLOR_PANEL_BORDER = (51, 65, 85) # 边框色
COLOR_TEXT_MAIN = (248, 250, 252) # 主文字
COLOR_TEXT_MUTED = (148, 163, 184) # 次要文字
COLOR_PRIMARY = (59, 130, 246)   # 蓝色
COLOR_SUCCESS = (16, 185, 129)   # 绿色 (确认/成功)
COLOR_WARNING = (245, 158, 11)   # 黄色 (Hinger铰链高亮)
COLOR_DANGER = (239, 68, 68)     # 红色 (认输/超时)
COLOR_CHIP = (79, 70, 229)       # 棋子颜色
COLOR_CHIP_EMPTY = (30, 41, 59)  # 棋盘空槽底座

# MediaPipe 21个关节的标准骨骼拓扑连线
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # 大拇指
    (0, 5), (5, 6), (6, 7), (7, 8),        # 食指
    (5, 9), (9, 10), (10, 11), (11, 12),   # 中指与掌骨
    (9, 13), (13, 14), (14, 15), (15, 16), # 无名指
    (13, 17), (17, 18), (18, 19), (19, 20),# 小指
    (0, 17)                                # 掌心基底
]


def safe_load_font(font_names, size, bold=False):
    """
    Load fonts with fallbacks on different platforms.
    Try font files directly on Windows to avoid registry-related SysFont errors:
    TypeError: expected str, bytes or os.PathLike object, not int
    """
    # 1. 优先尝试直接加载 Windows 常见中英文字体物理路径（无需遍历注册表）
    if os.name == 'nt':
        win_dir = os.environ.get("WINDIR", r"C:\Windows")
        candidates = [
            "msyh.ttc", "msyhbd.ttc" if bold else "msyh.ttc",
            "simhei.ttf", "arial.ttf", "simsun.ttc"
        ]
        for fn in candidates:
            fp = os.path.join(win_dir, "Fonts", fn)
            if os.path.exists(fp):
                try:
                    f = pygame.font.Font(fp, size)
                    f.set_bold(bold)
                    return f
                except Exception:
                    pass

    # 2. 尝试标准系统字体扫描 SysFont
    try:
        return pygame.font.SysFont(font_names, size, bold=bold)
    except Exception:
        pass

    # 3. 终极保底：Pygame 内置默认字体
    try:
        f = pygame.font.Font(None, size)
        f.set_bold(bold)
        return f
    except Exception:
        return None


class HingerGameGUI:
    def __init__(self):
        pygame.init()
        pygame.font.init()
        self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.RESIZABLE)
        pygame.display.set_caption("Hinger Game - GUI & ASL Gesture Control")
        self.clock = pygame.time.Clock()

        # 状态机：'MENU', 'PLAYING', 'GAMEOVER'
        self.game_state = 'MENU'

        # 菜单配置项
        self.menu_mode = 'HUMAN_VS_AI'      # 'HUMAN_VS_AI', 'AI_VS_AI', 'HUMAN_VS_HUMAN'
        self.menu_first = 'HUMAN'          # 'HUMAN', 'AI'
        self.menu_ai_strategy = 'mcts'      # 'mcts', 'alphabeta', 'minimax'
        self.menu_time_limit = 60           # 60s, 30s, 0(无限制)

        # 游戏运行时数据
        self.board = None
        self.players = {}
        self.current_turn = 'A'
        self.turn_start_time = 0
        self.move_count = 0
        self.history_log = []
        self.winner_info = None

        # 手势与摄像头视觉模块
        self.cap = None
        self.camera_active = False
        self.latest_frame = None
        self.has_hand = False
        self.cam_lock = threading.Lock()
        self.camera_worker_running = True

        # Task 7 训练出的最优模型与 MediaPipe 实例
        self.gesture_ready = False
        self.clf_model = None
        self.detector = None
        self._init_gesture_model()
        self._init_camera()

        # 手势识别与二次确认状态
        self.current_detected_letter = None
        self.current_confidence = 0.0
        self.locked_letter = None           # 空格键锁定的待确认动作 (防手抖二次确认)
        self.lock_start_time = 0
        self.dwell_letter = None            # 持续悬停稳定的字母
        self.dwell_start_time = 0
        self.DWELL_DURATION = 1.5           # 1.5秒自动蓄力触发

        # 异步 AI 思考与观战暂停控制
        self.ai_thinking = False
        self.ai_computed_action = None
        self.is_paused = False
        self.ai_think_frame = 0
        self.hinger_cells = set()

        # 初始化自适应分辨率布局与字体
        self.asl_chart_orig = self._load_asl_chart()
        self.asl_chart_cache = None
        self.asl_chart_cache_size = None
        self.width = SCREEN_WIDTH
        self.height = SCREEN_HEIGHT
        self._recalc_layout(self.width, self.height)

        # 启动后台独立摄像头异步采集与手势追踪子线程
        if self.camera_active:
            self.cam_thread = threading.Thread(target=self._camera_worker, daemon=True)
            self.cam_thread.start()

    def _load_asl_chart(self):
        """Load the optional ASL reference chart image (docs/ASL手语.png)."""
        for path in ("docs/ASL手语.png", "ASL手语.png"):
            if os.path.exists(path):
                try:
                    with open(path, "rb") as f:
                        return pygame.image.load(f, "asl_chart.png").convert()
                except Exception as e:
                    print(f"[GUI] Could not load ASL chart {path}: {e}")
        return None

    def _init_gesture_model(self):
        """Load the Task 7 classifier and initialise MediaPipe Hand Landmarker."""
        if not HAS_MEDIAPIPE:
            print("[GUI] MediaPipe is unavailable. Gesture recognition is disabled.")
            return

        model_path = "best_model.pkl"
        task_path = "hand_landmarker.task"

        if not os.path.exists(model_path) or not os.path.exists(task_path):
            print(f"[GUI] Missing {model_path} or {task_path}. Run Task 7 to export the classifier.")
            return

        try:
            try:
                import numpy._core  # noqa: F401
            except ImportError:
                import numpy.core as _np_core
                sys.modules["numpy._core"] = _np_core
                sys.modules["numpy._core.multiarray"] = _np_core.multiarray
            with open(model_path, "rb") as f:
                model_data = pickle.load(f)
                self.clf_model = model_data["model"]
                self.clf_name = model_data.get("model_name", "Classifier")
                print(f"[GUI] Loaded the Task 7 classifier: {self.clf_name}")

            base_options = python.BaseOptions(model_asset_path=task_path)
            options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
            self.detector = vision.HandLandmarker.create_from_options(options)
            self.gesture_ready = True
            print("[GUI] MediaPipe hand tracking is ready.")
        except Exception as e:
            print(f"[GUI] Could not initialise gesture recognition: {e}")
            self.gesture_ready = False

    def _init_camera(self):
        """Open the webcam if available. Keyboard and mouse input still work without it."""
        if not HAS_CV2:
            self.camera_active = False
            return
        try:
            self.cap = cv2.VideoCapture(0)
            if self.cap.isOpened():
                self.camera_active = True
                print("[GUI] Webcam ready.")
            else:
                self.camera_active = False
                print("[GUI] No webcam detected. Using keyboard and mouse input.")
        except Exception as e:
            print(f"[GUI] Could not open the webcam: {e}")
            self.camera_active = False

    def _camera_worker(self):
        """Capture frames and recognise gestures in a background thread."""
        from collections import deque, Counter
        pred_history = deque(maxlen=6)

        while self.camera_worker_running:
            if not self.camera_active or not self.cap or not self.cap.isOpened():
                time.sleep(0.1)
                continue

            ret, raw_frame = self.cap.read()
            if not ret:
                time.sleep(0.03)
                continue

            # 1. 界面呈现: 镜面翻转，符合人类照镜子直觉
            display_frame = cv2.flip(raw_frame, 1)
            h, w, _ = display_frame.shape
            detected_letter = None
            detected_conf = 0.0
            has_hand = False

            # 当轮到人类玩家回合且模型就绪时，执行实时视觉手势推断
            if self.gesture_ready and self.game_state == 'PLAYING':
                curr_p = self.players.get(self.current_turn, {})
                if curr_p.get('agent') is None:
                    # 关键核心修复: 对原始未镜像画面提取骨骼 (严格与训练集右手视角 100% 对齐)
                    rgb_raw = cv2.cvtColor(raw_frame, cv2.COLOR_BGR2RGB)
                    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_raw)
                    result = self.detector.detect(mp_img)

                    if result.hand_landmarks:
                        has_hand = True
                        landmarks = result.hand_landmarks[0]
                        handedness = result.handedness[0][0].category_name if result.handedness else "Right"

                        # 绘制在翻转后的显示画面上: X 坐标通过 (1.0 - x) 完美映射到镜像位置
                        for (p1, p2) in HAND_CONNECTIONS:
                            x1, y1 = int((1.0 - landmarks[p1].x) * w), int(landmarks[p1].y * h)
                            x2, y2 = int((1.0 - landmarks[p2].x) * w), int(landmarks[p2].y * h)
                            cv2.line(display_frame, (x1, y1), (x2, y2), (0, 255, 128), 2)
                        for lm in landmarks:
                            cx, cy = int((1.0 - lm.x) * w), int(lm.y * h)
                            cv2.circle(display_frame, (cx, cy), 4, (0, 200, 255), -1)

                        # 几何不变性归一化 (直接使用原始未镜像骨骼，与 Task 6 训练集 100% 一致)
                        coords = np.array([[lm.x, lm.y, lm.z] for lm in landmarks])
                        
                        # 兼容性增强: 如果玩家用了左手，通过 X 轴翻转自适应映射为右手几何
                        if handedness == "Left":
                            coords[:, 0] = -coords[:, 0]

                        wrist = coords[0]
                        shifted = coords - wrist
                        scale = np.linalg.norm(shifted[9])
                        if scale < 1e-6:
                            scale = np.max(np.linalg.norm(shifted, axis=1))
                            if scale < 1e-6:
                                scale = 1.0
                        feat = (shifted / scale).reshape(1, 63)

                        try:
                            probs = self.clf_model.predict_proba(feat)[0]
                            max_idx = int(np.argmax(probs))
                            pred_char = self.clf_model.classes_[max_idx]
                            conf = float(probs[max_idx])

                            # 置信度门限过滤: 大于 35% 才计入候选
                            if conf >= 0.35:
                                pred_history.append((pred_char, conf))
                            else:
                                pred_history.append((None, 0.0))

                            # 滑动窗口多数表决平滑 (消除抽搐抖动)
                            valid_preds = [ch for ch, c in pred_history if ch is not None]
                            if len(valid_preds) >= 3:
                                most_common, count = Counter(valid_preds).most_common(1)[0]
                                if count >= 2:
                                    detected_letter = most_common
                                    matched_confs = [c for ch, c in pred_history if ch == most_common]
                                    detected_conf = sum(matched_confs) / len(matched_confs)
                        except Exception as e:
                            pass
                    else:
                        pred_history.clear()

            with self.cam_lock:
                self.latest_frame = display_frame
                self.has_hand = has_hand
                self.current_detected_letter = detected_letter
                self.current_confidence = detected_conf

            time.sleep(0.015)  # 保持后台约 35 FPS 采集，兼顾流畅度与低功耗

    def _recalc_layout(self, w, h):
        """Recalculate panel dimensions and font sizes when the window changes."""
        self.width = max(1000, w)
        self.height = max(600, h)

        scale = min(self.width / 1600.0, self.height / 900.0)
        scale = max(0.80, min(scale, 1.80))
        self.scale = scale

        # 动态字体缩放 (使用安全加载器，防止 Windows 字体注册表损坏导致 SysFont TypeError 崩溃)
        self.font_title = safe_load_font("microsoftyahei,simhei,arial", int(26 * scale), bold=True)
        self.font_sub = safe_load_font("microsoftyahei,simhei,arial", int(19 * scale), bold=True)
        self.font_chip = safe_load_font("arial,trebuchetms", int(25 * scale), bold=True)
        self.font_text = safe_load_font("microsoftyahei,simhei,arial", int(15 * scale))
        self.font_huge = safe_load_font("microsoftyahei,simhei,arial", int(40 * scale), bold=True)

        # 顶部返回与暂停导航按钮 (固定在右上角)
        btn_w = int(160 * scale)
        btn_h = int(42 * scale)
        self.btn_back_rect = pygame.Rect(self.width - btn_w - int(25 * scale), int(20 * scale), btn_w, btn_h)
        self.btn_pause_rect = pygame.Rect(self.btn_back_rect.left - btn_w - int(15 * scale), int(20 * scale), btn_w, btn_h)

        # 左侧 5x5 棋盘
        board_area_w = int(self.width * 0.46)
        board_area_h = self.height - int(230 * scale)
        self.board_size = min(board_area_w, board_area_h)
        self.board_size = max(360, self.board_size)
        self.cell_size = self.board_size // 5
        self.board_x = int(self.width * 0.04)
        self.board_y = int(self.height * 0.13)

        # 棋盘下方赛况看板
        score_y = self.board_y + self.board_size + int(20 * scale)
        score_h = max(80, self.height - score_y - int(20 * scale))
        self.score_panel_rect = pygame.Rect(self.board_x - 15, score_y, self.board_size + 30, score_h)

        # 右侧两块面板 (摄像头取景 + 动作决策看板)
        right_x = self.board_x + self.board_size + int(self.width * 0.04)
        right_w = max(420, self.width - right_x - int(self.width * 0.03))

        cam_h = int((self.height - self.board_y - int(45 * scale)) * 0.52)
        self.cam_panel_rect = pygame.Rect(right_x, self.board_y, right_w, cam_h)

        act_y = self.cam_panel_rect.bottom + int(15 * scale)
        act_h = self.height - act_y - int(20 * scale)
        self.action_panel_rect = pygame.Rect(right_x, act_y, right_w, act_h)

    def _update_hinger_cells(self):
        """Find the hinger cells on the current board."""
        self.hinger_cells = set()
        if not self.board:
            return
        base_regions = self.board.numRegions()
        for r in range(5):
            for c in range(5):
                if self.board.grid[r][c] == 1:
                    self.board.grid[r][c] = 0
                    if self.board.numRegions() > base_regions:
                        self.hinger_cells.add((r, c))
                    self.board.grid[r][c] = 1

    def reset_game(self):
        """Start a new match with the selected settings."""
        grid = [[1 for _ in range(5)] for _ in range(5)]
        self.board = State(grid)
        self._update_hinger_cells()

        ai_bot_1 = Agent(name="AI_Bot_Alpha") if 'AI' in self.menu_mode else None
        ai_bot_2 = Agent(name="AI_Bot_Beta") if self.menu_mode == 'AI_VS_AI' else None

        if self.menu_mode == 'HUMAN_VS_AI':
            if self.menu_first == 'HUMAN':
                pA = {'agent': None, 'name': 'Player (Human)', 'score': 100, 'time': 0}
                pB = {'agent': ai_bot_1, 'name': f'AI ({self.menu_ai_strategy.upper()})', 'score': 100, 'time': 0}
            else:
                pA = {'agent': ai_bot_1, 'name': f'AI ({self.menu_ai_strategy.upper()})', 'score': 100, 'time': 0}
                pB = {'agent': None, 'name': 'Player (Human)', 'score': 100, 'time': 0}
        elif self.menu_mode == 'AI_VS_AI':
            pA = {'agent': ai_bot_1, 'name': 'AI_Alpha', 'score': 100, 'time': 0}
            pB = {'agent': ai_bot_2, 'name': 'AI_Beta', 'score': 100, 'time': 0}
        else: # HUMAN_VS_HUMAN
            pA = {'agent': None, 'name': 'Player 1', 'score': 100, 'time': 0}
            pB = {'agent': None, 'name': 'Player 2', 'score': 100, 'time': 0}

        self.players = {'A': pA, 'B': pB}
        self.current_turn = 'A'
        self.turn_start_time = time.time()
        self.move_count = 0
        self.history_log = [f"=== Hinger match started | Mode: {self.menu_mode} | Turn limit: {self.menu_time_limit}s ==="]
        self.winner_info = None
        self.locked_letter = None
        self.dwell_letter = None
        self.ai_thinking = False
        self.ai_computed_action = None
        self.is_paused = False
        self.game_state = 'PLAYING'

    def run(self):
        """Run the main event and rendering loop."""
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.VIDEORESIZE:
                    self.screen = pygame.display.set_mode((event.w, event.h), pygame.RESIZABLE)
                    self._recalc_layout(event.w, event.h)
                else:
                    self.handle_event(event)

            self.screen.fill(COLOR_BG)

            if self.game_state == 'MENU':
                self.render_menu()
            elif self.game_state == 'PLAYING':
                self.update_game_logic()
                self.render_gameplay()
            elif self.game_state == 'GAMEOVER':
                self.render_gameplay()
                self.render_gameover_modal()

            pygame.display.flip()
            self.clock.tick(FPS)

        self.camera_worker_running = False
        if self.cap and self.cap.isOpened():
            self.cap.release()
        pygame.quit()

    # ==================== 事件响应与交互 ====================

    def handle_event(self, event):
        if self.game_state == 'MENU':
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                mx, my = event.pos
                self._handle_menu_click(mx, my)

        elif self.game_state == 'PLAYING':
            mx, my = pygame.mouse.get_pos() if event.type == pygame.MOUSEBUTTONDOWN else (0, 0)

            # 1. 随时返回菜单：按下 [ESC] 或点击右上角红色 [返回菜单]
            if (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE and not self.locked_letter) or \
               (event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and self.btn_back_rect.collidepoint(mx, my)):
                self.game_state = 'MENU'
                self.ai_thinking = False
                self.ai_computed_action = None
                return

            # 2. 暂停/继续对战：按 [TAB]，或在 AI 对战时按 [空格]，或点击右上角 [暂停] 按钮
            if (event.type == pygame.KEYDOWN and event.key == pygame.K_TAB) or \
               (event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE and self.menu_mode == 'AI_VS_AI') or \
               (event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and self.btn_pause_rect.collidepoint(mx, my)):
                self.is_paused = not self.is_paused
                return

            curr_p = self.players[self.current_turn]
            if curr_p['agent'] is None: # 人类回合
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    action = self._get_clicked_action(mx, my)
                    if action:
                        self.execute_move(action)

                elif event.type == pygame.KEYDOWN:
                    # 键盘直接打字母 (A-Y)
                    if pygame.K_a <= event.key <= pygame.K_y:
                        act = chr(event.key).upper()
                        self.execute_move(act)
                    # 键盘打 Z 认输
                    elif event.key == pygame.K_z:
                        self.execute_move('Z')
                    # 空格键手势防抖双重确认
                    elif event.key == pygame.K_SPACE and self.menu_mode != 'AI_VS_AI':
                        if self.locked_letter:
                            # 已经锁定了，再次敲空格确认执行落子！
                            self.execute_move(self.locked_letter)
                            self.locked_letter = None
                        elif self.current_detected_letter:
                            # 第一次敲空格：锁定当前手势字母
                            self.locked_letter = self.current_detected_letter
                            self.lock_start_time = time.time()
                    elif event.key == pygame.K_ESCAPE:
                        self.locked_letter = None

        elif self.game_state == 'GAMEOVER':
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r:
                    self.reset_game()
                elif event.key == pygame.K_ESCAPE:
                    self.game_state = 'MENU'

    def _get_clicked_action(self, mx, my):
        """Convert a mouse position to a board cell letter."""
        if self.board_x <= mx <= self.board_x + self.board_size and \
           self.board_y <= my <= self.board_y + self.board_size:
            c = (mx - self.board_x) // self.cell_size
            r = (my - self.board_y) // self.cell_size
            if 0 <= r < 5 and 0 <= c < 5:
                letters = ["ABCDE", "FGHIJ", "KLMNO", "PQRST", "UVWXY"]
                return letters[r][c]
        return None

    def execute_move(self, action):
        """Apply a move and determine whether it ends the match."""
        curr = self.players[self.current_turn]
        opp_turn = 'B' if self.current_turn == 'A' else 'A'
        opp = self.players[opp_turn]

        turn_duration = time.time() - self.turn_start_time
        curr['time'] += turn_duration

        # 1. 认输动作 'Z'
        if action == 'Z':
            self.history_log.append(f"[{curr['name']}] played Z and conceded.")
            self.winner_info = (opp['score'], opp['name'], "Player wins by concession")
            self.game_state = 'GAMEOVER'
            self._save_history_to_file()
            return

        # 2. 检查非法移动 (Section 3.3 规则：下在空单元格或非法坐标，直接判负)
        letters = ["ABCDE", "FGHIJ", "KLMNO", "PQRST", "UVWXY"]
        r, c = -1, -1
        for row_idx, row_str in enumerate(letters):
            if action in row_str:
                r = row_idx
                c = row_str.index(action)
                break

        if r == -1 or c == -1 or self.board.grid[r][c] != 1:
            self.history_log.append(f"[{curr['name']}] attempted illegal move [{action}] (empty or invalid cell).")
            self.winner_info = (opp['score'], opp['name'], f"Player wins after illegal move [{action}]")
            self.game_state = 'GAMEOVER'
            self._save_history_to_file()
            return

        # 3. 正常落子
        cost, bonus = self.board.move(action)
        curr['score'] = curr['score'] - cost + bonus
        self.move_count += 1
        self.history_log.append(f"Move {self.move_count}: {curr['name']} played [{action}] (cost {cost}, bonus {bonus}, score {curr['score']})")

        # 4. 更新盘面真正的 Hinger 铰链点列表
        self._update_hinger_cells()

        # 5. 终局判断 (棋盘清空)
        active_cells = sum(sum(r) for r in self.board.grid)
        if active_cells == 0:
            scoreA = self.players['A']['score']
            scoreB = self.players['B']['score']
            nameA = self.players['A']['name']
            nameB = self.players['B']['name']
            if scoreA > scoreB:
                self.winner_info = (scoreA, nameA, "Player wins with the higher score")
            elif scoreB > scoreA:
                self.winner_info = (scoreB, nameB, "Player wins with the higher score")
            else:
                self.winner_info = (scoreA, "Draw", "Both players scored the same")
            self.game_state = 'GAMEOVER'
            self._save_history_to_file()
            return

        # 切换回合
        self.current_turn = opp_turn
        self.turn_start_time = time.time()
        self.locked_letter = None
        self.dwell_letter = None
        self.ai_thinking = False
        self.ai_computed_action = None

    def _ai_worker(self, agent, board_grid, mode):
        """Run the AI search in a background thread."""
        try:
            state_copy = State([row[:] for row in board_grid])
            action = agent.next_move(state_copy, mode=mode)
            self.ai_computed_action = action if action is not None else 'Z'
        except Exception as e:
            print(f"[AI Thread Exception] {e}")
            self.ai_computed_action = 'Z'
        finally:
            self.ai_thinking = False

    def update_game_logic(self):
        """Update the turn timer, AI moves and gesture hold each frame."""
        if self.is_paused:
            return

        curr = self.players[self.current_turn]
        opp_turn = 'B' if self.current_turn == 'A' else 'A'
        opp = self.players[opp_turn]

        # 1. 超时判负检查 (仅人类回合限时生效)
        elapsed = time.time() - self.turn_start_time
        if curr['agent'] is None and self.menu_time_limit > 0 and elapsed > self.menu_time_limit:
            self.history_log.append(f"[{curr['name']}] exceeded the {self.menu_time_limit}s turn limit.")
            self.winner_info = (opp['score'], opp['name'], "Player wins on timeout")
            self.game_state = 'GAMEOVER'
            self._save_history_to_file()
            return

        # 2. AI 自动落子 (多线程异步非阻塞驱动)
        if curr['agent'] is not None:
            if self.ai_computed_action is not None:
                act = self.ai_computed_action
                self.ai_computed_action = None
                self.ai_thinking = False
                self.execute_move(act)
            elif not self.ai_thinking:
                if elapsed >= 0.35:
                    self.ai_thinking = True
                    t = threading.Thread(
                        target=self._ai_worker,
                        args=(curr['agent'], self.board.grid, self.menu_ai_strategy),
                        daemon=True
                    )
                    t.start()

        # 3. 摄像头手势 1.5 秒悬停蓄力确认机制 (仅在未主动按空格锁定且手势稳定时)
        elif self.camera_active and self.current_detected_letter and not self.locked_letter:
            if self.current_detected_letter == self.dwell_letter:
                dwell_time = time.time() - self.dwell_start_time
                if dwell_time >= self.DWELL_DURATION:
                    # 稳固保持 1.5 秒，自动确认落子！
                    self.execute_move(self.dwell_letter)
                    self.dwell_letter = None
            else:
                self.dwell_letter = self.current_detected_letter
                self.dwell_start_time = time.time()
        else:
            self.dwell_letter = None

    def _save_history_to_file(self):
        """Write the match log to a text file in match_history."""
        history_dir = "match_history"
        os.makedirs(history_dir, exist_ok=True)
        fn = os.path.join(history_dir, f"MatchHistory_{int(time.time())}.txt")
        with open(fn, 'w', encoding='utf-8') as f:
            f.write('\n'.join(self.history_log))
            if self.winner_info:
                f.write(f"\nResult: [{self.winner_info[1]}], score: {self.winner_info[0]} ({self.winner_info[2]})\n")
        print(f"[GUI] Match history saved to {fn}")

    # ==================== 界面渲染部分 ====================

    def render_menu(self):
        """Draw the main menu."""
        title_s = self.font_huge.render("HINGER GAME", True, COLOR_PRIMARY)
        self.screen.blit(title_s, (self.width // 2 - title_s.get_width() // 2, int(self.height * 0.08)))

        sub_s = self.font_sub.render("Advanced Coursework GUI - Customization & Settings", True, COLOR_TEXT_MUTED)
        self.screen.blit(sub_s, (self.width // 2 - sub_s.get_width() // 2, int(self.height * 0.16)))

        panel_w = 700
        panel_h = 490
        panel_y = int(self.height * 0.22)
        panel_rect = pygame.Rect(self.width // 2 - panel_w // 2, panel_y, panel_w, panel_h)
        pygame.draw.rect(self.screen, COLOR_PANEL_BG, panel_rect, border_radius=16)
        pygame.draw.rect(self.screen, COLOR_PANEL_BORDER, panel_rect, 2, border_radius=16)

        start_y = panel_y + 30
        gap = 85

        # 1. 对战模式
        self._draw_menu_option("Game mode",
                               [("Human vs AI", "HUMAN_VS_AI"), ("Watch AI vs AI", "AI_VS_AI"), ("Two players", "HUMAN_VS_HUMAN")],
                               self.menu_mode, start_y)
        # 2. 先手选择
        self._draw_menu_option("First turn",
                               [("Human first", "HUMAN"), ("AI first", "AI")],
                               self.menu_first, start_y + gap)
        # 3. AI 策略
        self._draw_menu_option("AI strategy",
                               [("MCTS", "mcts"), ("Alpha-Beta", "alphabeta"), ("Minimax", "minimax")],
                               self.menu_ai_strategy, start_y + gap * 2)
        # 4. 限时设置
        self._draw_menu_option("Turn time limit",
                               [("60 seconds", 60), ("30 seconds", 30), ("No limit", 0)],
                               self.menu_time_limit, start_y + gap * 3)

        # 开始对局按钮
        btn_w = 260
        btn_h = 50
        btn_x = self.width // 2 - btn_w // 2
        btn_y = start_y + gap * 4 + 10
        btn_rect = pygame.Rect(btn_x, btn_y, btn_w, btn_h)
        mx, my = pygame.mouse.get_pos()
        hover = btn_rect.collidepoint(mx, my)

        pygame.draw.rect(self.screen, COLOR_PRIMARY if hover else (37, 99, 235), btn_rect, border_radius=10)
        btn_txt = self.font_sub.render("Start match", True, (255, 255, 255))
        self.screen.blit(btn_txt, (btn_rect.centerx - btn_txt.get_width() // 2, btn_rect.centery - btn_txt.get_height() // 2))

    def _draw_menu_option(self, label, options, current_val, y_pos):
        lbl_surf = self.font_sub.render(label, True, COLOR_TEXT_MAIN)
        self.screen.blit(lbl_surf, (self.width // 2 - 310, y_pos))

        for idx, (opt_label, opt_val) in enumerate(options):
            x = self.width // 2 - 310 + idx * 215
            y = y_pos + 26
            w, h = 200, 36
            rect = pygame.Rect(x, y, w, h)

            is_sel = (opt_val == current_val)
            mx, my = pygame.mouse.get_pos()
            is_hover = rect.collidepoint(mx, my)

            bg_color = COLOR_PRIMARY if is_sel else ((51, 65, 85) if is_hover else (30, 41, 59))
            border_color = (147, 197, 253) if is_sel else COLOR_PANEL_BORDER

            pygame.draw.rect(self.screen, bg_color, rect, border_radius=8)
            pygame.draw.rect(self.screen, border_color, rect, 2 if is_sel else 1, border_radius=8)

            txt_color = (255, 255, 255) if is_sel else COLOR_TEXT_MUTED
            txt_surf = self.font_text.render(opt_label, True, txt_color)
            self.screen.blit(txt_surf, (rect.centerx - txt_surf.get_width() // 2, rect.centery - txt_surf.get_height() // 2))

    def _handle_menu_click(self, mx, my):
        panel_y = int(self.height * 0.22)
        start_y = panel_y + 30
        gap = 85

        # 开始按钮点击
        btn_rect = pygame.Rect(self.width // 2 - 130, start_y + gap * 4 + 10, 260, 50)
        if btn_rect.collidepoint(mx, my):
            self.reset_game()
            return

        configs = [
            (start_y, [('HUMAN_VS_AI', 0), ('AI_VS_AI', 1), ('HUMAN_VS_HUMAN', 2)], 'mode'),
            (start_y + gap, [('HUMAN', 0), ('AI', 1)], 'first'),
            (start_y + gap * 2, [('mcts', 0), ('alphabeta', 1), ('minimax', 2)], 'strategy'),
            (start_y + gap * 3, [(60, 0), (30, 1), (0, 2)], 'time')
        ]
        for row_y, opts, field in configs:
            if row_y + 26 <= my <= row_y + 62:
                for val, idx in opts:
                    x0 = self.width // 2 - 310 + idx * 215
                    if x0 <= mx <= x0 + 200:
                        if field == 'mode': self.menu_mode = val
                        elif field == 'first': self.menu_first = val
                        elif field == 'strategy': self.menu_ai_strategy = val
                        elif field == 'time': self.menu_time_limit = val

    def render_gameplay(self):
        """Draw the board and the match information panels."""
        letters = ["ABCDE", "FGHIJ", "KLMNO", "PQRST", "UVWXY"]
        mx, my = pygame.mouse.get_pos()

        # ================= 0. 顶部导航与快捷控制栏 =================
        title_txt = self.font_title.render("HINGER GAME", True, COLOR_PRIMARY)
        self.screen.blit(title_txt, (self.board_x - 15, 22))
        sub_info = f"Mode: {self.menu_mode}  |  AI: {self.menu_ai_strategy.upper()}  |  {'Paused' if self.is_paused else 'In play'}"
        self.screen.blit(self.font_text.render(sub_info, True, COLOR_WARNING if self.is_paused else COLOR_TEXT_MUTED), (self.board_x - 15, 62))

        # 暂停/继续按钮
        p_hover = self.btn_pause_rect.collidepoint(mx, my)
        p_bg = (55, 65, 81) if p_hover else COLOR_PANEL_BG
        pygame.draw.rect(self.screen, p_bg, self.btn_pause_rect, border_radius=8)
        pygame.draw.rect(self.screen, COLOR_WARNING if self.is_paused else COLOR_PANEL_BORDER, self.btn_pause_rect, 1, border_radius=8)
        p_txt = "Resume (Tab)" if self.is_paused else "Pause (Tab)"
        p_surf = self.font_text.render(p_txt, True, COLOR_WARNING if self.is_paused else COLOR_TEXT_MAIN)
        self.screen.blit(p_surf, (self.btn_pause_rect.centerx - p_surf.get_width() // 2, self.btn_pause_rect.centery - p_surf.get_height() // 2))

        # 返回菜单按钮
        b_hover = self.btn_back_rect.collidepoint(mx, my)
        b_bg = (185, 28, 28) if b_hover else (127, 29, 29)
        pygame.draw.rect(self.screen, b_bg, self.btn_back_rect, border_radius=8)
        pygame.draw.rect(self.screen, (239, 68, 68), self.btn_back_rect, 1, border_radius=8)
        b_surf = self.font_text.render("Menu (Esc)", True, (255, 255, 255))
        self.screen.blit(b_surf, (self.btn_back_rect.centerx - b_surf.get_width() // 2, self.btn_back_rect.centery - b_surf.get_height() // 2))

        # ================= 1. 左侧：5x5 棋盘绘制 =================
        board_panel = pygame.Rect(self.board_x - 15, self.board_y - 15, self.board_size + 30, self.board_size + 30)
        pygame.draw.rect(self.screen, COLOR_PANEL_BG, board_panel, border_radius=16)
        pygame.draw.rect(self.screen, COLOR_PANEL_BORDER, board_panel, 2, border_radius=16)

        # 当前手势或锁定的高亮目标格子
        target_highlight_letter = self.locked_letter or self.current_detected_letter

        for r in range(5):
            for c in range(5):
                cx = self.board_x + c * self.cell_size + self.cell_size // 2
                cy = self.board_y + r * self.cell_size + self.cell_size // 2
                radius = self.cell_size // 2 - 10
                cell_val = self.board.grid[r][c]
                letter = letters[r][c]

                # 底座空槽 (0 的状态：凹陷底座)
                pygame.draw.circle(self.screen, (22, 30, 46), (cx, cy), radius)
                pygame.draw.circle(self.screen, (40, 50, 70), (cx, cy), radius, 2)

                if cell_val == 1:
                    # 实体筹码 (1 的状态：芯片)
                    is_hovered = math.hypot(mx - cx, my - cy) <= radius
                    is_gesture_target = (letter == target_highlight_letter)

                    if is_gesture_target:
                        chip_color = (16, 185, 129) if self.locked_letter else (99, 102, 241)
                    else:
                        chip_color = (99, 102, 241) if is_hovered else COLOR_CHIP

                    pygame.draw.circle(self.screen, chip_color, (cx, cy), radius - 3)
                    # 边缘反光
                    pygame.draw.circle(self.screen, (165, 180, 252), (cx, cy), radius - 3, 3)

                    # 字母标识 (A-Y)
                    txt = self.font_chip.render(letter, True, (255, 255, 255))
                    self.screen.blit(txt, (cx - txt.get_width() // 2, cy - txt.get_height() // 2))

                    # 智能高亮真正的 Hinger 关键铰链点
                    if (r, c) in self.hinger_cells:
                        pygame.draw.circle(self.screen, COLOR_WARNING, (cx, cy), radius + 2, 3)

                    # 视觉手势瞄准光环 (当手势对准该字母时，显示外围霓虹青色瞄准光圈)
                    if is_gesture_target:
                        ring_col = COLOR_SUCCESS if self.locked_letter else (56, 189, 248)
                        pygame.draw.circle(self.screen, ring_col, (cx, cy), radius + 6, 2)

        # ================= 2. 棋盘下方：赛况看板 =================
        score_panel = self.score_panel_rect
        pygame.draw.rect(self.screen, COLOR_PANEL_BG, score_panel, border_radius=12)
        pygame.draw.rect(self.screen, COLOR_PANEL_BORDER, score_panel, 1, border_radius=12)

        pA, pB = self.players['A'], self.players['B']
        turnA = ">> " if self.current_turn == 'A' else "   "
        turnB = ">> " if self.current_turn == 'B' else "   "

        infoA = f"{turnA}[A] {pA['name']}: {pA['score']} pts ({pA['time']:.1f}s)"
        infoB = f"{turnB}[B] {pB['name']}: {pB['score']} pts ({pB['time']:.1f}s)"

        colA = COLOR_SUCCESS if self.current_turn == 'A' else COLOR_TEXT_MUTED
        colB = COLOR_SUCCESS if self.current_turn == 'B' else COLOR_TEXT_MUTED

        surfA = self.font_sub.render(infoA, True, colA)
        surfB = self.font_sub.render(infoB, True, colB)
        line_gap = max(6, int(6 * self.scale))
        total_h = surfA.get_height() + line_gap + surfB.get_height()
        start_y = score_panel.y + max(8, (score_panel.height - total_h) // 2)
        self.screen.blit(surfA, (score_panel.x + 20, start_y))
        self.screen.blit(surfB, (score_panel.x + 20, start_y + surfA.get_height() + line_gap))

        # ================= 3. 右上角：摄像头实时捕获与骨骼姿态 =================
        cam_panel = self.cam_panel_rect
        pygame.draw.rect(self.screen, COLOR_PANEL_BG, cam_panel, border_radius=16)
        pygame.draw.rect(self.screen, COLOR_PANEL_BORDER, cam_panel, 2, border_radius=16)

        cam_title = self.font_sub.render("Webcam and hand tracking", True, COLOR_TEXT_MAIN)
        self.screen.blit(cam_title, (cam_panel.x + 20, cam_panel.y + 14))

        # 自适应摄像头尺寸 (基于标题真实高度留足间距，彻底杜绝重叠)
        cam_top = cam_panel.y + 14 + cam_title.get_height() + 10
        cam_preview_h = max(100, cam_panel.bottom - cam_top - 16)
        cam_preview_w = int(cam_preview_h * (4.0 / 3.0))
        if cam_preview_w > int(cam_panel.width * 0.58):
            cam_preview_w = int(cam_panel.width * 0.58)
            cam_preview_h = int(cam_preview_w * (3.0 / 4.0))

        # 从线程安全缓冲区提取最新视频帧与手部状态
        frame_to_show = None
        has_hand = False
        with self.cam_lock:
            if self.latest_frame is not None:
                frame_to_show = self.latest_frame.copy()
            has_hand = self.has_hand

        if self.camera_active and frame_to_show is not None:
            frame_rgb = cv2.cvtColor(frame_to_show, cv2.COLOR_BGR2RGB)
            frame_resized = cv2.resize(frame_rgb, (cam_preview_w, cam_preview_h))
            cam_surf = pygame.image.frombuffer(frame_resized.tobytes(), (cam_preview_w, cam_preview_h), 'RGB')
            self.screen.blit(cam_surf, (cam_panel.x + 20, cam_top))

            # 骨骼追踪状态指示角标
            stat_col = COLOR_SUCCESS if has_hand else (148, 163, 184)
            stat_txt = "Hand tracked" if has_hand else "Waiting for hand..."
            stat_surf = self.font_text.render(stat_txt, True, stat_col)
            badge_rect = pygame.Rect(cam_panel.x + 26, cam_top + 6, stat_surf.get_width() + 12, stat_surf.get_height() + 6)
            pygame.draw.rect(self.screen, (15, 23, 42), badge_rect, border_radius=5)
            self.screen.blit(stat_surf, (badge_rect.x + 6, badge_rect.y + 3))
        else:
            no_cam_box = pygame.Rect(cam_panel.x + 20, cam_top, cam_preview_w, cam_preview_h)
            pygame.draw.rect(self.screen, (20, 28, 44), no_cam_box, border_radius=10)
            txt_nc = self.font_text.render("No webcam. Use mouse or keys.", True, COLOR_TEXT_MUTED)
            self.screen.blit(txt_nc, (no_cam_box.centerx - txt_nc.get_width() // 2, no_cam_box.centery - txt_nc.get_height() // 2))

        # 倒计时显示与步数统计
        info_x = cam_panel.x + 20 + cam_preview_w + 28
        elapsed = time.time() - self.turn_start_time
        remain = max(0, self.menu_time_limit - elapsed) if self.menu_time_limit > 0 else 999
        timer_col = COLOR_DANGER if remain <= 10 else COLOR_PRIMARY

        timer_title = self.font_text.render("Time left", True, COLOR_TEXT_MUTED)
        self.screen.blit(timer_title, (info_x, cam_top))

        timer_txt = self.font_huge.render(f"{int(remain)}s" if self.menu_time_limit > 0 else "∞", True, timer_col)
        timer_y = cam_top + timer_title.get_height() + 6
        self.screen.blit(timer_txt, (info_x, timer_y))

        move_txt = self.font_text.render(f"Moves: {self.move_count}", True, COLOR_TEXT_MAIN)
        move_y = max(timer_y + timer_txt.get_height() + 24, cam_panel.y + int(cam_panel.height * 0.62))
        self.screen.blit(move_txt, (info_x, move_y))

        # ================= 4. 右下角：动作决策、手势识别与 ASL 参照表 =================
        action_panel = self.action_panel_rect
        pygame.draw.rect(self.screen, COLOR_PANEL_BG, action_panel, border_radius=16)
        pygame.draw.rect(self.screen, COLOR_PANEL_BORDER, action_panel, 2, border_radius=16)

        # 底部快捷键栏先确定位置，确保上方文字与 ASL 参照图均不会越界
        ctrl_bar = self.font_text.render("Esc menu | Tab pause | Space confirm | A-Y move | Z concede", True, (200, 200, 200))
        ctrl_y = action_panel.bottom - ctrl_bar.get_height() - 14
        self.screen.blit(ctrl_bar, (action_panel.x + 22, ctrl_y))

        # 右侧嵌入 ASL 手语参照图卡片 (等比缩放 + 白色圆角底框)
        left_zone_w = action_panel.width - 44
        if self.asl_chart_orig is not None:
            chart_max_w = int(action_panel.width * 0.45)
            chart_max_h = max(80, ctrl_y - (action_panel.y + 18) - 10)
            orig_w, orig_h = self.asl_chart_orig.get_size()
            inner_pad = 8
            ratio = min((chart_max_w - 2 * inner_pad) / orig_w, (chart_max_h - 2 * inner_pad) / orig_h)
            scaled_w = max(40, int(orig_w * ratio))
            scaled_h = max(40, int(orig_h * ratio))

            if self.asl_chart_cache_size != (scaled_w, scaled_h):
                self.asl_chart_cache = pygame.transform.smoothscale(self.asl_chart_orig, (scaled_w, scaled_h))
                self.asl_chart_cache_size = (scaled_w, scaled_h)

            card_w = scaled_w + 2 * inner_pad
            card_h = scaled_h + 2 * inner_pad
            card_x = action_panel.right - card_w - 18
            card_y = action_panel.y + 16 + max(0, (chart_max_h - card_h) // 2)
            pygame.draw.rect(self.screen, (255, 255, 255), (card_x, card_y, card_w, card_h), border_radius=10)
            pygame.draw.rect(self.screen, COLOR_PANEL_BORDER, (card_x, card_y, card_w, card_h), 1, border_radius=10)
            self.screen.blit(self.asl_chart_cache, (card_x + inner_pad, card_y + inner_pad))

            left_zone_w = max(200, card_x - (action_panel.x + 22) - 16)

        act_x = action_panel.x + 22
        act_lbl = self.font_sub.render("Move and gesture confirmation", True, COLOR_TEXT_MAIN)
        self.screen.blit(act_lbl, (act_x, action_panel.y + 14))
        cur_y = action_panel.y + 14 + act_lbl.get_height() + 14

        def render_fit_heading(text, color):
            surf = self.font_huge.render(text, True, color)
            if surf.get_width() > left_zone_w:
                surf = self.font_title.render(text, True, color)
            return surf

        curr_p = self.players[self.current_turn]
        if curr_p['agent'] is not None:
            # AI 回合面板状态
            if self.is_paused:
                cand_txt = render_fit_heading("Match paused", COLOR_WARNING)
                self.screen.blit(cand_txt, (act_x, cur_y))
                cur_y += cand_txt.get_height() + 12
                pause_tip = self.font_text.render("Press Tab or click Resume.", True, COLOR_TEXT_MUTED)
                self.screen.blit(pause_tip, (act_x, cur_y))
            elif self.ai_thinking:
                self.ai_think_frame += 1
                dots = "." * ((self.ai_think_frame // 12) % 4)
                cand_txt = render_fit_heading(f"AI thinking{dots}", COLOR_WARNING)
                self.screen.blit(cand_txt, (act_x, cur_y))
                cur_y += cand_txt.get_height() + 12
                think_tip = self.font_text.render(f"Searching with {self.menu_ai_strategy.upper()}...", True, COLOR_SUCCESS)
                self.screen.blit(think_tip, (act_x, cur_y))
            else:
                cand_txt = render_fit_heading(f"{curr_p['name']}'s turn", COLOR_PRIMARY)
                self.screen.blit(cand_txt, (act_x, cur_y))
                cur_y += cand_txt.get_height() + 12
                ai_tip = self.font_text.render("Preparing the next move...", True, COLOR_TEXT_MUTED)
                self.screen.blit(ai_tip, (act_x, cur_y))
        else:
            # 人类回合面板状态
            current_candidate = self.locked_letter or self.current_detected_letter
            cand_str = f"[ {current_candidate} ]" if current_candidate else "Show a gesture"

            conf_str = ""
            if current_candidate and not self.locked_letter and self.current_confidence > 0:
                conf_str = f"({self.current_confidence:.0%})"

            cand_col = COLOR_WARNING if self.locked_letter else (COLOR_SUCCESS if current_candidate else COLOR_PRIMARY)
            cand_txt = render_fit_heading(cand_str, cand_col)
            self.screen.blit(cand_txt, (act_x, cur_y))

            if conf_str:
                conf_surf = self.font_sub.render(conf_str, True, COLOR_SUCCESS)
                if cand_txt.get_width() + 12 + conf_surf.get_width() <= left_zone_w:
                    conf_y = cur_y + (cand_txt.get_height() - conf_surf.get_height()) // 2
                    self.screen.blit(conf_surf, (act_x + cand_txt.get_width() + 12, conf_y))
                else:
                    cur_y += cand_txt.get_height() + 4
                    self.screen.blit(conf_surf, (act_x, cur_y))
                    cur_y += conf_surf.get_height() + 6
                    cand_txt = None

            if cand_txt is not None:
                cur_y += cand_txt.get_height() + 14

            # 动态蓄力进度条或锁定状态提示 (宽度严格限制在左半区 left_zone_w 内)
            if self.locked_letter:
                lock_tip = self.font_text.render(f"Locked {self.locked_letter}. Press Space to play.", True, COLOR_WARNING)
                self.screen.blit(lock_tip, (act_x, cur_y))
                lock_tip2 = self.font_text.render("Press Esc to cancel.", True, COLOR_TEXT_MUTED)
                self.screen.blit(lock_tip2, (act_x, cur_y + lock_tip.get_height() + 6))
            elif self.dwell_letter and self.dwell_letter == self.current_detected_letter:
                dwell_time = time.time() - self.dwell_start_time
                ratio = min(1.0, dwell_time / self.DWELL_DURATION)

                bar_w = min(320, left_zone_w)
                bar_h = 16
                pygame.draw.rect(self.screen, (20, 28, 44), (act_x, cur_y, bar_w, bar_h), border_radius=8)
                fill_w = int(bar_w * ratio)
                if fill_w > 0:
                    pygame.draw.rect(self.screen, COLOR_SUCCESS, (act_x, cur_y, fill_w, bar_h), border_radius=8)
                pygame.draw.rect(self.screen, COLOR_PANEL_BORDER, (act_x, cur_y, bar_w, bar_h), 1, border_radius=8)

                pct_txt = self.font_text.render(f"Hold steady to play: {int(ratio * 100)}%", True, COLOR_SUCCESS)
                self.screen.blit(pct_txt, (act_x, cur_y + bar_h + 10))
            else:
                flow_tip = self.font_text.render("Space: lock, then Space to play.", True, COLOR_TEXT_MUTED)
                self.screen.blit(flow_tip, (act_x, cur_y))
                flow_tip2 = self.font_text.render("Or hold a gesture for 1.5s to play.", True, COLOR_TEXT_MUTED)
                self.screen.blit(flow_tip2, (act_x, cur_y + flow_tip.get_height() + 8))

    def render_gameover_modal(self):
        """Draw the match result dialog."""
        overlay = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 180))
        self.screen.blit(overlay, (0, 0))

        box = pygame.Rect(self.width // 2 - 300, self.height // 2 - 180, 600, 360)
        pygame.draw.rect(self.screen, COLOR_PANEL_BG, box, border_radius=16)
        pygame.draw.rect(self.screen, COLOR_SUCCESS if "wins" in self.winner_info[2] else COLOR_WARNING, box, 3, border_radius=16)

        t1 = self.font_huge.render("Match over", True, (255, 255, 255))
        self.screen.blit(t1, (box.centerx - t1.get_width() // 2, box.y + 40))

        score, winner, reason = self.winner_info
        t2 = self.font_title.render(f"Result: {winner} ({score} pts)", True, COLOR_SUCCESS)
        self.screen.blit(t2, (box.centerx - t2.get_width() // 2, box.y + 120))

        t3 = self.font_sub.render(f"{reason}", True, COLOR_TEXT_MUTED)
        self.screen.blit(t3, (box.centerx - t3.get_width() // 2, box.y + 175))

        t4 = self.font_text.render("Match log saved in match_history/", True, COLOR_PRIMARY)
        self.screen.blit(t4, (box.centerx - t4.get_width() // 2, box.y + 230))

        t5 = self.font_sub.render("R to restart  |  Esc for menu", True, (255, 255, 255))
        self.screen.blit(t5, (box.centerx - t5.get_width() // 2, box.y + 285))


if __name__ == '__main__':
    game = HingerGameGUI()
    game.run()
