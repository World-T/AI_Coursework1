#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

Includes gameplay loop and play function for Task 3

@author: [Group Number] (100564842, 100567845, 100567853, and 100565862)
@date:   15/10/2026

"""

from a1_state import State
from a2_agent import Agent
import time


def play(state, agentA, agentB):
    """
    模拟完整的 Hinger 游戏对局。
    agentA 和 agentB 是 Agent 实例，传入 None 代表人类玩家。
    返回: 正常获胜返回 (score, winner_name)，平局返回 None。非法移动直接返回 winner_name。
    """
    # 初始化玩家信息，初始分数设定为 100 分
    players = {
        'A': {'agent': agentA, 'name': agentA.name if agentA else "Human_A", 'score': 100},
        'B': {'agent': agentB, 'name': agentB.name if agentB else "Human_B", 'score': 100}
    }

    current_turn = 'A'

    print("=== Hinger 游戏开始 ===")
    print(state)

    # 交替回合，直到棋盘清空或发生中断
    while True:
        # 检查棋盘上是否还有值为 1 的格子 (活动细胞)
        active_cells = sum(sum(row) for row in state.grid)
        if active_cells == 0:
            print("\n棋盘已清空，游戏正常结束！")
            break

        curr = players[current_turn]
        opp_turn = 'B' if current_turn == 'A' else 'A'
        opp = players[opp_turn]

        # 获取当前棋盘上所有合法的字母动作 (A-Y)
        letters = ["ABCDE", "FGHIJ", "KLMNO", "PQRST", "UVWXY"]
        valid_moves = []
        for r in range(State.size):
            for c in range(State.size):
                if state.grid[r][c] == 1:
                    valid_moves.append(letters[r][c])

        # 'Z' 是合法的特殊动作，代表认输
        valid_moves.append('Z')

        # ---------------- 玩家输入获取阶段 ----------------
        if curr['agent'] is None:
            # 人类回合
            print(f"\n👉 轮到 {curr['name']} 了 (当前分数: {curr['score']})")
            # print(f"合法移动提示: {valid_moves}") # 可选：正式演示时可以注释掉这行不提示
            action = input("请输入落子字母 (A-Y) 或 Z(认输): ").strip().upper()
        else:
            # AI 回合
            print(f"\n🤖 AI {curr['name']} 正在思考... (当前分数: {curr['score']})")
            time.sleep(1)  # 稍微停顿，让人能看清终端
            action = curr['agent'].next_move(state) # 默认alphabeta策略
            if action is None:
                action = 'Z'  # 如果 AI 实在没地方走，执行认输
            print(f"AI 决定落子: {action}")

        # ---------------- 判决与结算阶段 ----------------

        # 1. 检测非法移动 (如输错字母、下在空格子上等)
        if action not in valid_moves or len(action) != 1:
            print(f"\n⚠️ 非法移动！'{action}' 不是当前棋盘的有效动作。")
            print(f"判决：直接判负！获胜者是: {opp['name']}")
            return opp['name']

        # 2. 检测 Z 认输动作
        if action == 'Z':
            print(f"\n🏳️ {curr['name']} 选择了 Z，宣布认输！")
            print(f"获胜者是: {opp['name']}")
            return (opp['score'], opp['name'])

        # 3. 执行正常落子，获取扣分和加分
        cost, bonus = state.move(action)
        curr['score'] = curr['score'] - cost + bonus

        print(f"落子 {action} 结算 -> Cost扣除: {cost}, Bonus奖励: {bonus}")
        print(
            f"最新赛况 - {players['A']['name']}: {players['A']['score']} 分 | {players['B']['name']}: {players['B']['score']} 分")
        print("-" * 15)
        print(state)

        # 切换到对手回合
        current_turn = opp_turn

    # ---------------- 游戏自然结束判定 ----------------
    print("\n=== 最终结算 ===")
    scoreA = players['A']['score']
    scoreB = players['B']['score']
    nameA = players['A']['name']
    nameB = players['B']['name']

    print(f"{nameA}: {scoreA} 分")
    print(f"{nameB}: {scoreB} 分")

    if scoreA > scoreB:
        print(f"🏆 获胜者是: {nameA}")
        return (scoreA, nameA)
    elif scoreB > scoreA:
        print(f"🏆 获胜者是: {nameB}")
        return (scoreB, nameB)
    else:
        print("🤝 平分秋色，游戏平局！")
        return None


def tester():
    """测试用例，验证游戏主循环和不同对象的交互"""
    print("=== Hinger 游戏大厅 ===")

    # 构建一个简易开局，方便快速测试
    # grid = [
    #     [1, 1, 0, 0, 1],
    #     [1, 1, 0, 0, 0],
    #     [0, 0, 1, 1, 1],
    #     [0, 0, 0, 1, 1],
    #     [0, 0, 0, 0, 1]
    # ]

    grid = [
        [1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1]
    ]

    board = State(grid)

    print("请选择对战模式：")
    print("1. 人类 vs AI")
    print("2. AI vs AI (快速演示)")
    mode = input("请输入 1 或 2: ").strip()

    ai_bot = Agent("Alpha_Bot")

    if mode == '2':
        ai_bot_2 = Agent("Beta_Bot")
        play(board, ai_bot, ai_bot_2)
    else:
        play(board, None, ai_bot)


if __name__ == "__main__":
    tester()