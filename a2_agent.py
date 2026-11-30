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
    Task 2 [*] extension: Monte Carlo Tree Search (MCTS) node.
    Store the board, tree links and rewards used by the UCB1 policy.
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
        """Return whether all available moves have been expanded."""
        return len(self.untried_moves) == 0

    def is_terminal(self):
        """Return whether the board has no remaining counters."""
        return sum(sum(row) for row in self.state.grid) == 0

    def best_child(self, c_param=1.414):
        """
        Select the most promising child using UCB1.
        UCB1 balances exploitation against weighted exploration.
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
    Task 2: Hinger game agent.
    Support Minimax, Alpha-Beta and the optional MCTS strategy.
    """

    def __init__(self, name="C01"):
        """
        2.1) Set the agent name, defaulting to group C01.
        Provide the two required strategies and the Task 2 [*] MCTS extension.
        """
        self.name = name
        self.modes = ['minimax', 'alphabeta', 'mcts']
        self.search_depth = 3          # 极小极大搜索深度（深度为3已能在几秒内完成严密推演）
        self.mcts_simulations = 150    # MCTS 随机模拟次数（兼顾决策质量与响应速度）

    def __str__(self):
        """2.2) Return a readable description of the agent."""
        return f"Agent: {self.name} | Supported modes: {', '.join(self.modes)}"

    def get_possible_actions(self, state):
        """Return the move letters (A-Y) for active cells on the board."""
        letters = ["ABCDE", "FGHIJ", "KLMNO", "PQRST", "UVWXY"]
        actions = []
        for r in range(State.size):
            for c in range(State.size):
                if state.grid[r][c] == 1:
                    actions.append(letters[r][c])
        return actions

    def evaluate(self, state):
        """
        2.4) Evaluate a non-terminal state at the search depth limit.
        Remaining hingers give the player to move a chance to earn 100 bonus points.
        """
        return state.numHingers() * 50

    def next_move(self, state, mode='alphabeta'):
        """
        2.3) Choose a move for the given board and strategy.
        Default to Alpha-Beta. Minimax and MCTS are also available.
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
        Choose a move for a fast heuristic rollout.
        Prefer an available hinger for its 100-point bonus.
        Otherwise, favour moves with fewer active neighbours and lower costs.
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
        """Run MCTS selection, expansion, simulation and backpropagation."""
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
        """Search the game tree using Minimax."""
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
        """Search the game tree using Alpha-Beta pruning."""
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
    """2.5) Compare the moves and run times of Minimax, Alpha-Beta and MCTS."""
    print("=" * 60)
    print("=== Agent strategy benchmark (Group C01) ===")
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
    print("\nTest position:")
    print(test_state)

    print("\n--- Strategy comparison (search depth: 3) ---")

    # 1. 测试 Minimax 纯极大极小搜索
    t0 = time.time()
    mv_mini = agent.next_move(test_state, mode='minimax')
    t_mini = time.time() - t0
    print(f"[1] Minimax chose {mv_mini} in {t_mini:.4f}s")

    # 2. 测试 Alpha-Beta 剪枝优化
    t0 = time.time()
    mv_ab = agent.next_move(test_state, mode='alphabeta')
    t_ab = time.time() - t0
    speedup = (t_mini / t_ab) if t_ab > 0 else 1.0
    print(f"[2] Alpha-Beta chose {mv_ab} in {t_ab:.4f}s ({speedup:.1f}x faster than Minimax)")

    # 3. 测试 MCTS 蒙特卡洛树搜索 (Task 2 [*])
    t0 = time.time()
    mv_mcts = agent.next_move(test_state, mode='mcts')
    t_mcts = time.time() - t0
    print(f"[3] MCTS chose {mv_mcts} in {t_mcts:.4f}s ({agent.mcts_simulations} simulations)")

    print("\n[OK] Minimax, Alpha-Beta and MCTS benchmark completed.\n")


if __name__ == "__main__":
    tester()
