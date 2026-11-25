#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

Task 3 & 8 Higher: Interactive Pygame Graphical User Interface (GUI) with ASL Gesture Control
- 现代化暗黑质感宽屏交互布局，原生适配 2K/4K 高 DPI 显示
- 完整游戏状态机与灵活菜单：先手/后手配置、三款 AI 策略对抗 (MCTS, Alpha-Beta, Minimax)、回合时限设定
- 5x5 棋盘：1 为立体金属芯片筹码 (A-Y)，0 为凹陷空槽底座；动态琥珀金光环高亮 Hinger 关键铰链点
- 多模态操作支持：
  1. 视觉摄像头手势落子 (Task 8 HCI): MediaPipe 实时提取 21 关节骨骼并在画面同步绘制绿光骨架追踪
  2. 智能防抖双重确认：按 [空格键] 锁定手势字母，再次按 [空格键] 极速确认落子
  3. 悬停蓄力模式 (Hands-Free): 面对摄像头稳定保持手势 1.5 秒，动态蓄力进度条拉满自动落子
  4. 传统键鼠备用：鼠标直接点击棋盘格子、键盘直接敲击 [A-Y] 落子、按 [Z] 宣布认输
- 后台独立线程异步执行 AI 运算与视觉推理，保证 60 FPS 渲染绝无卡顿
- 对战历史回放记录 MatchHistory 自动导出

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

# 现代质感调色板 (Dark & Elegant Theme)
COLOR_BG = (15, 23, 42)          # 深蓝灰底色 #0f172a
COLOR_PANEL_BG = (30, 41, 59)    # 卡片面板底色 #1e293b
COLOR_PANEL_BORDER = (51, 65, 85) # 边框色
COLOR_TEXT_MAIN = (248, 250, 252) # 主文字
COLOR_TEXT_MUTED = (148, 163, 184) # 次要文字
COLOR_PRIMARY = (59, 130, 246)   # 活力蓝
COLOR_SUCCESS = (16, 185, 129)   # 翠绿 (确认/成功)
COLOR_WARNING = (245, 158, 11)   # 琥珀黄 (Hinger铰链高亮)
COLOR_DANGER = (239, 68, 68)     # 警戒红 (认输/超时)
COLOR_CHIP = (79, 70, 229)       # 棋子主体色 (蓝紫质感)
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
    跨平台安全字体加载器：
    避免部分 Windows 电脑注册表存在损坏键值时 pygame.font.SysFont 抛出 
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
        pygame.display.set_caption("Hinger AI Championship - Pygame Interactive GUI with ASL Vision")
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
        self.width = SCREEN_WIDTH
        self.height = SCREEN_HEIGHT
        self._recalc_layout(self.width, self.height)

        # 启动后台独立摄像头异步采集与手势追踪子线程
        if self.camera_active:
            self.cam_thread = threading.Thread(target=self._camera_worker, daemon=True)
            self.cam_thread.start()

    def _init_gesture_model(self):
        """加载 Task 7 导出的最优分类器 best_model.pkl 与 MediaPipe HandLandmarker"""
        if not HAS_MEDIAPIPE:
            print("[GUI] 系统未检测到 mediapipe 库，手势功能未启用。")
            return

        model_path = "best_model.pkl"
        task_path = "hand_landmarker.task"

        if not os.path.exists(model_path) or not os.path.exists(task_path):
            print(f"[GUI] 找不到 {model_path} 或 {task_path}，请先运行 Task 7 导出模型。")
            return

        try:
            with open(model_path, "rb") as f:
                model_data = pickle.load(f)
                self.clf_model = model_data["model"]
                self.clf_name = model_data.get("model_name", "Classifier")
                print(f"[GUI] 成功将 Task 7 最优模型【{self.clf_name}】载入内存！")

            base_options = python.BaseOptions(model_asset_path=task_path)
            options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
            self.detector = vision.HandLandmarker.create_from_options(options)
            self.gesture_ready = True
            print("[GUI] MediaPipe 手部骨骼检测管道就绪！")
        except Exception as e:
            print(f"[GUI] 手势识别模块初始化失败: {e}")
            self.gesture_ready = False

    def _init_camera(self):
        """尝试打开摄像头，若无硬件则优雅降级"""
        if not HAS_CV2:
            self.camera_active = False
            return
        try:
            self.cap = cv2.VideoCapture(0)
            if self.cap.isOpened():
                self.camera_active = True
                print("[GUI] 摄像头初始化成功。")
            else:
                self.camera_active = False
                print("[GUI] 未检测到摄像头设备，切换为纯键鼠操作模式。")
        except Exception as e:
            print(f"[GUI] 打开摄像头异常: {e}")
            self.camera_active = False

    def _camera_worker(self):
        """后台独立子线程采集摄像头并进行手势识别，彻底不阻塞 Pygame 60FPS 主渲染循环"""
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
        """自适应全屏与窗口缩放：重新计算所有模块卡片尺寸与字体"""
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
        """精准检测当前棋盘上真正的 Hinger 铰链点"""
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
        """根据菜单设置开启全新对局"""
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
        self.history_log = [f"=== Hinger 对局开始 | 模式: {self.menu_mode} | 时限: {self.menu_time_limit}s ==="]
        self.winner_info = None
        self.locked_letter = None
        self.dwell_letter = None
        self.ai_thinking = False
        self.ai_computed_action = None
        self.is_paused = False
        self.game_state = 'PLAYING'

    def run(self):
        """主循环"""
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
        """根据鼠标点击坐标换算点击的棋盘格子字母"""
        if self.board_x <= mx <= self.board_x + self.board_size and \
           self.board_y <= my <= self.board_y + self.board_size:
            c = (mx - self.board_x) // self.cell_size
            r = (my - self.board_y) // self.cell_size
            if 0 <= r < 5 and 0 <= c < 5:
                letters = ["ABCDE", "FGHIJ", "KLMNO", "PQRST", "UVWXY"]
                return letters[r][c]
        return None

    def execute_move(self, action):
        """执行落子与裁判逻辑"""
        curr = self.players[self.current_turn]
        opp_turn = 'B' if self.current_turn == 'A' else 'A'
        opp = self.players[opp_turn]

        turn_duration = time.time() - self.turn_start_time
        curr['time'] += turn_duration

        # 1. 认输动作 'Z'
        if action == 'Z':
            self.history_log.append(f"[{curr['name']}] 选择了 Z 认输！")
            self.winner_info = (opp['score'], opp['name'], "对手认输获胜")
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
            self.history_log.append(f"[{curr['name']}] 尝试了非法移动 [{action}] (空单元格或非法坐标)！")
            self.winner_info = (opp['score'], opp['name'], f"对手违规落子 [{action}] (空单元格/非法指令) 直接判负")
            self.game_state = 'GAMEOVER'
            self._save_history_to_file()
            return

        # 3. 正常落子
        cost, bonus = self.board.move(action)
        curr['score'] = curr['score'] - cost + bonus
        self.move_count += 1
        self.history_log.append(f"第 {self.move_count} 步: {curr['name']} 落子 [{action}] -> 扣除: {cost}, 奖励: {bonus} (现得分: {curr['score']})")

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
                self.winner_info = (scoreA, nameA, "得分最高获胜")
            elif scoreB > scoreA:
                self.winner_info = (scoreB, nameB, "得分最高获胜")
            else:
                self.winner_info = (scoreA, "平局", "双方分数相同")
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
        """后台独立子线程运行 AI 搜索决策"""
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
        """每帧游戏逻辑更新 (倒计时、AI 运算与手势蓄力触发)"""
        if self.is_paused:
            return

        curr = self.players[self.current_turn]
        opp_turn = 'B' if self.current_turn == 'A' else 'A'
        opp = self.players[opp_turn]

        # 1. 超时判负检查 (仅人类回合限时生效)
        elapsed = time.time() - self.turn_start_time
        if curr['agent'] is None and self.menu_time_limit > 0 and elapsed > self.menu_time_limit:
            self.history_log.append(f"[{curr['name']}] 思考超过 {self.menu_time_limit}s 超时判负！")
            self.winner_info = (opp['score'], opp['name'], "对手超时判负获胜")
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
        """将对战复盘记录保存为文本文件至 match_history 文件夹"""
        history_dir = "match_history"
        os.makedirs(history_dir, exist_ok=True)
        fn = os.path.join(history_dir, f"MatchHistory_{int(time.time())}.txt")
        with open(fn, 'w', encoding='utf-8') as f:
            f.write('\n'.join(self.history_log))
            if self.winner_info:
                f.write(f"\n最终裁判结果: 获胜者 [{self.winner_info[1]}], 得分: {self.winner_info[0]} ({self.winner_info[2]})\n")
        print(f"[GUI] 对局历史已导出至: {fn}")

    # ==================== 界面渲染部分 ====================

    def render_menu(self):
        """主菜单界面"""
        title_s = self.font_huge.render("HINGER AI CHAMPIONSHIP", True, COLOR_PRIMARY)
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
        self._draw_menu_option("对战模式 (Game Mode):", 
                               [("人机对战 (手势/键鼠)", "HUMAN_VS_AI"), ("AI 观战 (演示)", "AI_VS_AI"), ("双人同屏", "HUMAN_VS_HUMAN")],
                               self.menu_mode, start_y)
        # 2. 先手选择
        self._draw_menu_option("先手出招 (First Turn):", 
                               [("玩家先手", "HUMAN"), ("AI 先手", "AI")],
                               self.menu_first, start_y + gap)
        # 3. AI 策略
        self._draw_menu_option("AI 策略 (AI Mode):", 
                               [("MCTS (蒙特卡洛)", "mcts"), ("Alpha-Beta (剪枝)", "alphabeta"), ("Minimax (极小化)", "minimax")],
                               self.menu_ai_strategy, start_y + gap * 2)
        # 4. 限时设置
        self._draw_menu_option("每步思考限时 (Time Limit):", 
                               [("60 秒 (标准)", 60), ("30 秒 (快棋)", 30), ("无限制", 0)],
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
        btn_txt = self.font_sub.render("▶ 开 始 对 局", True, (255, 255, 255))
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
        """渲染正在进行中的棋盘与右侧仪表板"""
        letters = ["ABCDE", "FGHIJ", "KLMNO", "PQRST", "UVWXY"]
        mx, my = pygame.mouse.get_pos()

        # ================= 0. 顶部导航与快捷控制栏 =================
        title_txt = self.font_title.render("HINGER AI CHAMPIONSHIP", True, COLOR_PRIMARY)
        self.screen.blit(title_txt, (self.board_x - 15, 22))
        sub_info = f"模式: {self.menu_mode}  |  AI策略: {self.menu_ai_strategy.upper()}  |  状态: {'[已暂停]' if self.is_paused else '[对战进行中]'}"
        self.screen.blit(self.font_text.render(sub_info, True, COLOR_WARNING if self.is_paused else COLOR_TEXT_MUTED), (self.board_x - 15, 62))

        # 暂停/继续按钮
        p_hover = self.btn_pause_rect.collidepoint(mx, my)
        p_bg = (55, 65, 81) if p_hover else COLOR_PANEL_BG
        pygame.draw.rect(self.screen, p_bg, self.btn_pause_rect, border_radius=8)
        pygame.draw.rect(self.screen, COLOR_WARNING if self.is_paused else COLOR_PANEL_BORDER, self.btn_pause_rect, 1, border_radius=8)
        p_txt = "▶ 继续 (空格)" if self.is_paused else "暂停 (空格)"
        p_surf = self.font_text.render(p_txt, True, COLOR_WARNING if self.is_paused else COLOR_TEXT_MAIN)
        self.screen.blit(p_surf, (self.btn_pause_rect.centerx - p_surf.get_width() // 2, self.btn_pause_rect.centery - p_surf.get_height() // 2))

        # 返回菜单按钮
        b_hover = self.btn_back_rect.collidepoint(mx, my)
        b_bg = (185, 28, 28) if b_hover else (127, 29, 29)
        pygame.draw.rect(self.screen, b_bg, self.btn_back_rect, border_radius=8)
        pygame.draw.rect(self.screen, (239, 68, 68), self.btn_back_rect, 1, border_radius=8)
        b_surf = self.font_text.render("返回菜单 (ESC)", True, (255, 255, 255))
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

        infoA = f"{turnA}【A】{pA['name']}: {pA['score']} 分 (用时 {pA['time']:.1f}s)"
        infoB = f"{turnB}【B】{pB['name']}: {pB['score']} 分 (用时 {pB['time']:.1f}s)"

        colA = COLOR_SUCCESS if self.current_turn == 'A' else COLOR_TEXT_MUTED
        colB = COLOR_SUCCESS if self.current_turn == 'B' else COLOR_TEXT_MUTED

        self.screen.blit(self.font_sub.render(infoA, True, colA), (score_panel.x + 20, score_panel.y + 18))
        self.screen.blit(self.font_sub.render(infoB, True, colB), (score_panel.x + 20, score_panel.y + 52))

        # ================= 3. 右上角：摄像头实时捕获与骨骼姿态 =================
        cam_panel = self.cam_panel_rect
        pygame.draw.rect(self.screen, COLOR_PANEL_BG, cam_panel, border_radius=16)
        pygame.draw.rect(self.screen, COLOR_PANEL_BORDER, cam_panel, 2, border_radius=16)

        cam_title = self.font_sub.render("[ 摄像头实时取景与手势骨骼追踪 (Camera Feed) ]", True, COLOR_TEXT_MAIN)
        self.screen.blit(cam_title, (cam_panel.x + 20, cam_panel.y + 15))

        # 自适应摄像头尺寸
        cam_preview_h = cam_panel.height - 70
        cam_preview_w = int(cam_preview_h * (4.0 / 3.0))
        if cam_preview_w > int(cam_panel.width * 0.55):
            cam_preview_w = int(cam_panel.width * 0.55)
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
            self.screen.blit(cam_surf, (cam_panel.x + 20, cam_panel.y + 50))

            # 骨骼追踪状态指示角标
            stat_col = COLOR_SUCCESS if has_hand else (148, 163, 184)
            stat_txt = "● 骨骼跟踪锁定" if has_hand else "○ 等待手部入镜..."
            stat_surf = self.font_text.render(stat_txt, True, stat_col)
            badge_rect = pygame.Rect(cam_panel.x + 25, cam_panel.y + 55, stat_surf.get_width() + 10, stat_surf.get_height() + 4)
            pygame.draw.rect(self.screen, (15, 23, 42), badge_rect, border_radius=4)
            self.screen.blit(stat_surf, (cam_panel.x + 30, cam_panel.y + 57))
        else:
            no_cam_box = pygame.Rect(cam_panel.x + 20, cam_panel.y + 50, cam_preview_w, cam_preview_h)
            pygame.draw.rect(self.screen, (20, 28, 44), no_cam_box, border_radius=10)
            txt_nc = self.font_text.render("未连接摄像头 / 使用键鼠操作模式", True, COLOR_TEXT_MUTED)
            self.screen.blit(txt_nc, (no_cam_box.centerx - txt_nc.get_width() // 2, no_cam_box.centery - txt_nc.get_height() // 2))

        # 倒计时显示与步数统计
        info_x = cam_panel.x + cam_preview_w + 35
        elapsed = time.time() - self.turn_start_time
        remain = max(0, self.menu_time_limit - elapsed) if self.menu_time_limit > 0 else 999
        timer_col = COLOR_DANGER if remain <= 10 else COLOR_PRIMARY

        timer_title = self.font_text.render("本回合剩余时间:", True, COLOR_TEXT_MUTED)
        self.screen.blit(timer_title, (info_x, cam_panel.y + 45))

        timer_txt = self.font_huge.render(f"{int(remain)}s" if self.menu_time_limit > 0 else "∞", True, timer_col)
        self.screen.blit(timer_txt, (info_x, cam_panel.y + 75))

        move_txt = self.font_text.render(f"当前对局总步数: 第 {self.move_count} 步", True, COLOR_TEXT_MAIN)
        self.screen.blit(move_txt, (info_x, cam_panel.y + int(cam_panel.height * 0.62)))

        # ================= 4. 右下角：动作决策、手势识别与双重确认 =================
        action_panel = self.action_panel_rect
        pygame.draw.rect(self.screen, COLOR_PANEL_BG, action_panel, border_radius=16)
        pygame.draw.rect(self.screen, COLOR_PANEL_BORDER, action_panel, 2, border_radius=16)

        act_lbl = self.font_sub.render("[ 决策看板与双重确认 (Action & Confirmation) ]", True, COLOR_TEXT_MAIN)
        self.screen.blit(act_lbl, (action_panel.x + 20, action_panel.y + 15))

        curr_p = self.players[self.current_turn]
        if curr_p['agent'] is not None:
            # AI 回合面板状态
            if self.is_paused:
                cand_txt = self.font_huge.render("【 对局暂停中 】", True, COLOR_WARNING)
                self.screen.blit(cand_txt, (action_panel.x + 30, action_panel.y + 60))
                pause_tip = self.font_sub.render("对局已暂停，按 [TAB] 或点击右上角继续观战", True, COLOR_TEXT_MUTED)
                self.screen.blit(pause_tip, (action_panel.x + 30, action_panel.y + 140))
            elif self.ai_thinking:
                self.ai_think_frame += 1
                dots = "." * ((self.ai_think_frame // 12) % 4)
                cand_txt = self.font_huge.render(f"【 AI 思考中 {dots} 】", True, COLOR_WARNING)
                self.screen.blit(cand_txt, (action_panel.x + 30, action_panel.y + 60))
                think_tip = self.font_sub.render(f"正在后台异步推演 {self.menu_ai_strategy.upper()} 决策树...", True, COLOR_SUCCESS)
                self.screen.blit(think_tip, (action_panel.x + 30, action_panel.y + 140))
            else:
                cand_txt = self.font_huge.render(f"【 轮到 {curr_p['name']} 】", True, COLOR_PRIMARY)
                self.screen.blit(cand_txt, (action_panel.x + 30, action_panel.y + 60))
                ai_tip = self.font_sub.render(f"已就绪，正在准备下一回合出招调度...", True, COLOR_TEXT_MUTED)
                self.screen.blit(ai_tip, (action_panel.x + 30, action_panel.y + 140))
        else:
            # 人类回合面板状态
            current_candidate = self.locked_letter or self.current_detected_letter
            cand_str = f"【 {current_candidate} 】" if current_candidate else "【 待手势入镜 】"

            conf_str = ""
            if current_candidate and not self.locked_letter and self.current_confidence > 0:
                conf_str = f"(置信度: {self.current_confidence:.1%})"

            cand_col = COLOR_WARNING if self.locked_letter else (COLOR_SUCCESS if current_candidate else COLOR_PRIMARY)
            cand_txt = self.font_huge.render(cand_str, True, cand_col)
            self.screen.blit(cand_txt, (action_panel.x + 30, action_panel.y + 55))

            if conf_str:
                conf_surf = self.font_sub.render(conf_str, True, COLOR_SUCCESS)
                self.screen.blit(conf_surf, (action_panel.x + 35 + cand_txt.get_width(), action_panel.y + 68))

            # 动态蓄力进度条或锁定状态提示
            if self.locked_letter:
                lock_tip = self.font_sub.render(f"[已锁定手势 {self.locked_letter}] 按 [空格键] 确定落子！按 [ESC] 解除", True, COLOR_WARNING)
                self.screen.blit(lock_tip, (action_panel.x + 30, action_panel.y + 130))
            elif self.dwell_letter and self.dwell_letter == self.current_detected_letter:
                dwell_time = time.time() - self.dwell_start_time
                ratio = min(1.0, dwell_time / self.DWELL_DURATION)

                bar_x = action_panel.x + 30
                bar_y = action_panel.y + 120
                bar_w = min(400, action_panel.width - 60)
                bar_h = 16
                pygame.draw.rect(self.screen, (20, 28, 44), (bar_x, bar_y, bar_w, bar_h), border_radius=8)
                fill_w = int(bar_w * ratio)
                if fill_w > 0:
                    pygame.draw.rect(self.screen, COLOR_SUCCESS, (bar_x, bar_y, fill_w, bar_h), border_radius=8)
                pygame.draw.rect(self.screen, COLOR_PANEL_BORDER, (bar_x, bar_y, bar_w, bar_h), 1, border_radius=8)

                pct_txt = self.font_text.render(f"手势稳定蓄力中... {int(ratio * 100)}% (满格自动落子)", True, COLOR_SUCCESS)
                self.screen.blit(pct_txt, (bar_x, bar_y + 24))
            else:
                flow_tip = self.font_text.render("* 防抖双重确认: 敲击 [空格] 锁定手势，再次敲击 [空格] 立即落子", True, COLOR_TEXT_MUTED)
                self.screen.blit(flow_tip, (action_panel.x + 30, action_panel.y + 120))
                flow_tip2 = self.font_text.render("* 悬停自动落子: 镜头前保持手势 1.5 秒不动，自动触发充能落子", True, COLOR_TEXT_MUTED)
                self.screen.blit(flow_tip2, (action_panel.x + 30, action_panel.y + 150))

        # 底部快捷键全局操作提示
        ctrl_bar = self.font_text.render("快捷键: [ESC] 返回主菜单 | [TAB] 观战暂停 | [空格] 锁定/确认手势 | [A-Y] 键鼠落子 | [Z] 认输", True, (200, 200, 200))
        self.screen.blit(ctrl_bar, (action_panel.x + 30, action_panel.y + int(action_panel.height * 0.82)))

    def render_gameover_modal(self):
        """对局结束结算弹窗"""
        overlay = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 180))
        self.screen.blit(overlay, (0, 0))

        box = pygame.Rect(self.width // 2 - 300, self.height // 2 - 180, 600, 360)
        pygame.draw.rect(self.screen, COLOR_PANEL_BG, box, border_radius=16)
        pygame.draw.rect(self.screen, COLOR_SUCCESS if "获胜" in self.winner_info[2] else COLOR_WARNING, box, 3, border_radius=16)

        t1 = self.font_huge.render("=== 对 局 结 束 ===", True, (255, 255, 255))
        self.screen.blit(t1, (box.centerx - t1.get_width() // 2, box.y + 40))

        score, winner, reason = self.winner_info
        t2 = self.font_title.render(f"获胜者: {winner} ({score} 分)", True, COLOR_SUCCESS)
        self.screen.blit(t2, (box.centerx - t2.get_width() // 2, box.y + 120))

        t3 = self.font_sub.render(f"判决原因: {reason}", True, COLOR_TEXT_MUTED)
        self.screen.blit(t3, (box.centerx - t3.get_width() // 2, box.y + 175))

        t4 = self.font_text.render("对局复盘日志 MatchHistory 已自动导出至 match_history/ 目录！", True, COLOR_PRIMARY)
        self.screen.blit(t4, (box.centerx - t4.get_width() // 2, box.y + 230))

        t5 = self.font_sub.render("按 [R] 重新开局  |  按 [ESC] 返回主菜单", True, (255, 255, 255))
        self.screen.blit(t5, (box.centerx - t5.get_width() // 2, box.y + 285))


if __name__ == '__main__':
    game = HingerGameGUI()
    game.run()
