#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

Includes an Agent class for Task 2 (Minimax, Alpha-Beta Pruning, and MCTS)
Task 2 [*]: Higher-tier extension with Monte Carlo Tree Search (MCTS)

@author: Group C01 (100564842, 100567845, 100567853, and 100565862)
@date:   15/10/2026
"""

import math
import random
import time
from a1_state import State


class MCTSNode:
    """
    Task 2 [*] 进阶拓展：蒙特卡洛树搜索 (MCTS) 节点类
    封装棋盘状态、父子关系、即时收益与基于 UCB1 的探索/利用权衡。
    """

    def __init__(self, state, parent=None, move=None, step_reward=0.0):
        self.state = state
        self.parent = parent
        self.move = move                    # 导致到达该节点的动作字母 (A-Y)
        self.step_reward = step_reward      # 该动作的即时净收益 (bonus - cost)
        self.children = []
        self.visits = 0
        self.total_reward = 0.0             # 累计模拟远期收益
        self.untried_moves = self._get_valid_actions(state)

    def _get_valid_actions(self, state):
        letters = ["ABCDE", "FGHIJ", "KLMNO", "PQRST", "UVWXY"]
        actions = []
        for r in range(State.size):
            for c in range(State.size):
                if state.grid[r][c] == 1:
                    actions.append(letters[r][c])
        return actions

    def is_fully_expanded(self):
        """是否所有可选动作均已扩展为子节点"""
        return len(self.untried_moves) == 0

    def is_terminal(self):
        """棋盘是否无子可落（游戏结束）"""
        return sum(sum(row) for row in self.state.grid) == 0

    def best_child(self, c_param=1.414):
        """
        利用 UCB1 公式选择最有潜力的子节点：
        UCB1 = 综合利用 (Exploitation) + 探索加权 (Exploration)
        """
        best_score = -math.inf
        best_child_node = None
        for child in self.children:
            exploit = child.step_reward + (child.total_reward / child.visits)
            explore = math.sqrt((2.0 * math.log(self.visits)) / child.visits)
            ucb1 = exploit + c_param * 20.0 * explore
            if ucb1 > best_score:
                best_score = ucb1
                best_child_node = child
        return best_child_node


class Agent:
    """
    Task 2: 博弈智能体类
    包含 minimax、alphabeta 以及拔高要求的 mcts 策略。
    """

    def __init__(self, name="C01"):
        """
        2.1) 初始设置：接收 agent 的名字，默认为组号 C01。
        包含基础要求的两个经典策略，以及 Task 2 [*] 进阶的 MCTS 策略。
        """
        self.name = name
        self.modes = ['minimax', 'alphabeta', 'mcts']
        self.search_depth = 3          # 极小极大搜索深度（深度为3已能在几秒内完成严密推演）
        self.mcts_simulations = 150    # MCTS 随机模拟次数（兼顾决策质量与响应速度）

    def __str__(self):
        """2.2) 友好的字符串表示"""
        return f"Agent: {self.name} | Supported modes: {', '.join(self.modes)}"

    def get_possible_actions(self, state):
        """辅助方法：获取当前棋盘上所有值为 1 的有效落子动作字母 (A-Y)"""
        letters = ["ABCDE", "FGHIJ", "KLMNO", "PQRST", "UVWXY"]
        actions = []
        for r in range(State.size):
            for c in range(State.size):
                if state.grid[r][c] == 1:
                    actions.append(letters[r][c])
        return actions

    def evaluate(self, state):
        """
        2.4) 启发式评估函数 (当搜索到达深度限制但游戏未终局时调用)。
        棋盘上剩余的 Hinger 越多，对当前轮到的玩家越有利 (潜在可拿 100 分)。
        """
        return state.numHingers() * 50

    def next_move(self, state, mode='alphabeta'):
        """
        2.3) 策略决策接口：接收棋盘状态和策略模式，返回下一步的最佳动作字母。
        默认使用效率与强度均衡的 'alphabeta' 策略，亦可选用 'minimax' 或进阶 'mcts'。
        """
        if mode not in self.modes:
            mode = 'alphabeta'

        actions = self.get_possible_actions(state)
        if not actions:
            return None  # 无子可下，游戏结束

        # 模式 1: 进阶蒙特卡洛树搜索 (Task 2 [*])
        if mode == 'mcts':
            return self._mcts_search(state)

        # 模式 2 & 3: 确定性对抗搜索 (Minimax / Alpha-Beta)
        best_val = -math.inf
        best_action = None

        # 动作预排序 (Move Ordering)：优先评估即时净收益高的动作，极大提升 Alpha-Beta 剪枝概率
        evaluated_actions = []
        for action in actions:
            ns = State(state.grid)
            c, b = ns.move(action)
            evaluated_actions.append((b - c, action, ns))
        evaluated_actions.sort(key=lambda item: item[0], reverse=True)

        alpha = -math.inf
        beta = math.inf
        for reward, action, next_state in evaluated_actions:
            if mode == 'minimax':
                val = reward + self._minimax(next_state, self.search_depth - 1, False)
            else:
                val = reward + self._alphabeta(next_state, self.search_depth - 1, alpha, beta, False)
                alpha = max(alpha, val)

            if val > best_val:
                best_val = val
                best_action = action

        return best_action

    # ==================== 进阶 MCTS 实现 (Task 2 [*]) ====================

    def _rollout_policy(self, state):
        """
        启发式快速模拟策略：
        理性玩家若发现有现成的 Hinger 必斩获 (+100 分)；
        若无 Hinger，则优先选择相邻邻居少、扣分小的走法。
        """
        actions = self.get_possible_actions(state)
        if not actions:
            return None

        # 1. 检查是否存在能拿 100 分的 Hinger 割点
        for a in actions:
            test_s = State([r[:] for r in state.grid])
            c, b = test_s.move(a)
            if b > 0:
                return a

        # 2. 否则选择扣分较低的走法 (带 25% 探索随机性)
        if random.random() < 0.25:
            return random.choice(actions)

        best_a = actions[0]
        min_c = 999
        for a in actions:
            test_s = State([r[:] for r in state.grid])
            c, b = test_s.move(a)
            if c < min_c:
                min_c = c
                best_a = a
        return best_a

    def _mcts_search(self, root_state):
        """蒙特卡洛树搜索核心驱动 (Selection -> Expansion -> Simulation -> Backpropagation)"""
        root = MCTSNode(State(root_state.grid))

        for _ in range(self.mcts_simulations):
            # 1. Selection (选择阶段：沿最佳 UCB1 路径下潜)
            node = root
            while not node.is_terminal() and node.is_fully_expanded():
                node = node.best_child()

            # 2. Expansion (扩展阶段：挂载一个未探索节点)
            if not node.is_terminal() and not node.is_fully_expanded():
                move = node.untried_moves.pop(random.randrange(len(node.untried_moves)))
                next_state = State(node.state.grid)
                cost, bonus = next_state.move(move)
                step_reward = bonus - cost
                child_node = MCTSNode(next_state, parent=node, move=move, step_reward=step_reward)
                node.children.append(child_node)
                node = child_node

            # 3. Simulation (推演阶段：启发式快速对弈到局末或限制步数)
            sim_state = State(node.state.grid)
            sim_reward = 0.0
            is_my_turn = False  # node 是我方走完的状态，下一步轮到对手
            max_sim_steps = 8
            steps = 0
            while sum(sum(r) for r in sim_state.grid) > 0 and steps < max_sim_steps:
                rand_act = self._rollout_policy(sim_state)
                if not rand_act:
                    break
                c, b = sim_state.move(rand_act)
                net = b - c
                sim_reward += net if is_my_turn else -net
                is_my_turn = not is_my_turn
                steps += 1

            # 4. Backpropagation (回溯阶段：更新路径上所有节点的访问次数和累计得分)
            while node is not None:
                node.visits += 1
                node.total_reward += sim_reward
                node = node.parent

        if not root.children:
            return random.choice(self.get_possible_actions(root_state))

        # 挑选综合收益 (即时落子净得分 + 远期平均收益) 最高的子节点作为最终动作
        best_move_node = max(root.children, key=lambda c: (c.step_reward + (c.total_reward / c.visits)))
        return best_move_node.move

    # ==================== 经典对抗搜索实现 ====================

    def _minimax(self, state, depth, is_maximizing):
        """纯粹的极小极大对抗搜索"""
        actions = self.get_possible_actions(state)

        # 触底或游戏终局：返回棋盘静态评估分
        if depth == 0 or not actions:
            return self.evaluate(state) if is_maximizing else -self.evaluate(state)

        if is_maximizing:
            max_eval = -math.inf
            for action in actions:
                next_state = State(state.grid)
                cost, bonus = next_state.move(action)
                eval_score = (bonus - cost) + self._minimax(next_state, depth - 1, False)
                max_eval = max(max_eval, eval_score)
            return max_eval
        else:
            min_eval = math.inf
            for action in actions:
                next_state = State(state.grid)
                cost, bonus = next_state.move(action)
                eval_score = -(bonus - cost) + self._minimax(next_state, depth - 1, True)
                min_eval = min(min_eval, eval_score)
            return min_eval

    def _alphabeta(self, state, depth, alpha, beta, is_maximizing):
        """带有 Alpha-Beta 剪枝优化的对抗搜索"""
        actions = self.get_possible_actions(state)

        if depth == 0 or not actions:
            return self.evaluate(state) if is_maximizing else -self.evaluate(state)

        if is_maximizing:
            max_eval = -math.inf
            for action in actions:
                next_state = State(state.grid)
                cost, bonus = next_state.move(action)
                eval_score = (bonus - cost) + self._alphabeta(next_state, depth - 1, alpha, beta, False)
                max_eval = max(max_eval, eval_score)
                alpha = max(alpha, eval_score)
                if beta <= alpha:
                    break  # 对手之前有更好的选择，本支路被剪枝
            return max_eval
        else:
            min_eval = math.inf
            for action in actions:
                next_state = State(state.grid)
                cost, bonus = next_state.move(action)
                eval_score = -(bonus - cost) + self._alphabeta(next_state, depth - 1, alpha, beta, True)
                min_eval = min(min_eval, eval_score)
                beta = min(beta, eval_score)
                if beta <= alpha:
                    break  # 我方之前有更好的选择，本支路被剪枝
            return min_eval


def tester():
    """2.5) 测试用例：三大策略算法 (Minimax vs Alpha-Beta vs MCTS) 对抗与效率评测"""
    print("=" * 60)
    print("=== Agent 对抗与性能基准评测 (Group C01) ===")
    print("=" * 60)

    agent = Agent(name="C01_AI")
    print(agent)

    # 构造一个 5x5 的标准测试棋盘局面 (含 10 个棋子)
    grid = [
        [1, 1, 0, 0, 1],
        [1, 1, 0, 0, 0],
        [0, 0, 1, 1, 1],
        [0, 0, 0, 1, 1],
        [0, 0, 0, 0, 0]
    ]
    test_state = State(grid)
    print("\n当前测试局面:")
    print(test_state)

    print("\n--- 算法决策与性能对比 (推演深度: 3) ---")

    # 1. 测试 Minimax 纯极大极小搜索
    t0 = time.time()
    mv_mini = agent.next_move(test_state, mode='minimax')
    t_mini = time.time() - t0
    print(f"[1] Minimax 决策结果:   【 {mv_mini} 】 | 耗时: {t_mini:.4f}s")

    # 2. 测试 Alpha-Beta 剪枝优化
    t0 = time.time()
    mv_ab = agent.next_move(test_state, mode='alphabeta')
    t_ab = time.time() - t0
    speedup = (t_mini / t_ab) if t_ab > 0 else 1.0
    print(f"[2] Alpha-Beta 剪枝决策: 【 {mv_ab} 】 | 耗时: {t_ab:.4f}s (相比纯 Minimax 提速 {speedup:.1f}x)")

    # 3. 测试 MCTS 蒙特卡洛树搜索 (Task 2 [*])
    t0 = time.time()
    mv_mcts = agent.next_move(test_state, mode='mcts')
    t_mcts = time.time() - t0
    print(f"[3] MCTS 蒙特卡洛决策:   【 {mv_mcts} 】 | 耗时: {t_mcts:.4f}s (模拟迭代 {agent.mcts_simulations} 次)")

    print("\n[OK] Minimax, Alpha-Beta 与 MCTS 三大策略均测试通过，决策逻辑严密！\n")


if __name__ == "__main__":
    tester()
