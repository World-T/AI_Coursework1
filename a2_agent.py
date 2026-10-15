#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

Includes an Agent class for Task 2

@author: [Group Number] (100564842, 100567845, 100567853, and 100565862)
@date:   15/10/2026

"""

import math
from a1_state import State  # 导入刚才写好的状态类


class Agent:
    def __init__(self, name="A9"):
        """
        2.1) 初始设置：接收 agent 的名字，默认为组号。
        包含作业要求的两个策略模式。
        """
        self.name = name
        self.modes = ['minimax', 'alphabeta']
        self.search_depth = 3  # 核心限制：往下推演的深度。如果不加限制，5x5的棋盘会算到天荒地老==========================

    def __str__(self):
        """2.2) 友好的字符串表示"""
        return f"Agent: {self.name} | Supported modes: {', '.join(self.modes)}"

    def get_possible_actions(self, state):
        """辅助方法：获取当前棋盘上所有值为 1 的格子的坐标字母 (A-Y)"""
        letters = ["ABCDE", "FGHIJ", "KLMNO", "PQRST", "UVWXY"]
        actions = []
        for r in range(State.size):
            for c in range(State.size):
                if state.grid[r][c] == 1:
                    actions.append(letters[r][c])
        return actions

    def evaluate(self, state):
        """
        辅助方法：启发式评估函数 (当搜索到达深度限制，但游戏没结束时调用)。
        在这个简易版本中，我们通过判断棋盘上剩余的 Hinger 数量来打分。
        Hinger 越多，对当前轮到的玩家越有利。
        """
        return state.numHingers() * 50

    def next_move(self, state, mode='alphabeta'):
        """
        2.3) 接收棋盘状态和策略，返回下一步的最佳动作字母。
        """
        if mode not in self.modes:
            mode = 'alphabeta'  # 默认使用更优的策略

        actions = self.get_possible_actions(state)
        if not actions:
            return None  # 无路可走，游戏结束

        best_val = -math.inf
        best_action = None

        # 遍历第一步的所有可能
        for action in actions:
            next_state = State(state.grid)  # 创造平行宇宙棋盘
            cost, bonus = next_state.move(action)  # 模拟落子
            reward = bonus - cost  # 这步棋我们的净收益

            # 我们走完后，轮到对手（is_maximizing = False）
            if mode == 'minimax':
                val = reward + self._minimax(next_state, self.search_depth - 1, False)
            else:
                val = reward + self._alphabeta(next_state, self.search_depth - 1, -math.inf, math.inf, False)

            # 选出总体收益最高的一步
            if val > best_val:
                best_val = val
                best_action = action

        return best_action

    def _minimax(self, state, depth, is_maximizing):
        """纯粹的极小极大算法"""
        actions = self.get_possible_actions(state)

        # 触底或游戏结束：返回棋盘的静态估值
        if depth == 0 or not actions:
            return self.evaluate(state) if is_maximizing else -self.evaluate(state)

        if is_maximizing:
            max_eval = -math.inf
            for action in actions:
                next_state = State(state.grid)
                cost, bonus = next_state.move(action)
                reward = bonus - cost

                # 我们的总收益 = 这一步的收益 + 之后深度的收益
                eval_score = reward + self._minimax(next_state, depth - 1, False)
                max_eval = max(max_eval, eval_score)
            return max_eval

        else:
            min_eval = math.inf
            for action in actions:
                next_state = State(state.grid)
                cost, bonus = next_state.move(action)
                reward = bonus - cost

                # 轮到对手，对手的得分相当于我们的失分 (所以是 -reward)
                # 并且加上后续轮到我们时的最好结果
                eval_score = -reward + self._minimax(next_state, depth - 1, True)
                min_eval = min(min_eval, eval_score)
            return min_eval

    def _alphabeta(self, state, depth, alpha, beta, is_maximizing):
        """带有剪枝优化的极小极大算法 (极大提升搜索速度)"""
        actions = self.get_possible_actions(state)

        if depth == 0 or not actions:
            return self.evaluate(state) if is_maximizing else -self.evaluate(state)

        if is_maximizing:
            max_eval = -math.inf
            for action in actions:
                next_state = State(state.grid)
                cost, bonus = next_state.move(action)
                reward = bonus - cost

                eval_score = reward + self._alphabeta(next_state, depth - 1, alpha, beta, False)
                max_eval = max(max_eval, eval_score)
                alpha = max(alpha, eval_score)  # 更新已知的最好下限

                if beta <= alpha:
                    break  # 剪枝：对手之前有更好的选择，不会走这条路
            return max_eval

        else:
            min_eval = math.inf
            for action in actions:
                next_state = State(state.grid)
                cost, bonus = next_state.move(action)
                reward = bonus - cost

                eval_score = -reward + self._alphabeta(next_state, depth - 1, alpha, beta, True)
                min_eval = min(min_eval, eval_score)
                beta = min(beta, eval_score)  # 更新对手已知的最好上限

                if beta <= alpha:
                    break  # 剪枝
            return min_eval


def tester():
    """2.5) 测试用例，直接运行文件时自动调用"""
    import time  # 引入时间模块进行性能测试

    print("--- 初始化 Agent 测试 ---")
    my_agent = Agent(name="AI_Crusher")
    print(my_agent)

    # 构造一个 5x5 的局面
    grid = [
        [1, 1, 0, 0, 1],
        [1, 1, 0, 0, 0],
        [0, 0, 1, 1, 1],
        [0, 0, 0, 1, 1],
        [0, 0, 0, 0, 0]
    ]

    # grid = [
    #     [1, 1, 1, 1, 1],
    #     [1, 1, 1, 1, 1],
    #     [1, 1, 1, 1, 1],
    #     [1, 1, 1, 1, 1],
    #     [1, 1, 1, 1, 1]
    # ]

    test_state = State(grid)
    print("\n当前局面评估:")
    print(test_state)

    print("\n--- 算法对决 (思考深度: 3) ---")

    # 1. 测试 Minimax 耗时
    start_time_m = time.time()
    move_m = my_agent.next_move(test_state, mode='minimax')
    end_time_m = time.time()
    time_m = end_time_m - start_time_m
    print(f"Minimax 算法算出的最佳落子: {move_m}")
    print(f"Minimax 耗时: {time_m:.4f} 秒\n")

    # 2. 测试 Alpha-Beta 耗时
    start_time_ab = time.time()
    move_ab = my_agent.next_move(test_state, mode='alphabeta')
    end_time_ab = time.time()
    time_ab = end_time_ab - start_time_ab
    print(f"Alpha-Beta 剪枝算出的最佳落子: {move_ab}")
    print(f"Alpha-Beta 耗时: {time_ab:.4f} 秒\n")

    # 3. 性能对比报告
    if move_m == move_ab:
        speedup = time_m / (time_ab + 1e-9)  # 加 1e-9 防止分母为 0
        print(f">>> 测试结论: 两种算法得出相同最优解 {move_m}。")
        print(f">>> 效率提升: Alpha-Beta 剪枝比纯 Minimax 快了约 {speedup:.1f} 倍！")
    else:
        print(">>> 警告: 两种算法得出的最优解不一致，请检查逻辑！")


if __name__ == '__main__':
    tester()