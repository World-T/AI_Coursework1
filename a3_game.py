#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

Includes gameplay loop and play function for Task 3

@author: Group C01 (100564842, 100567845, 100567853, and 100565862)
@date:   15/10/2026

"""

from a1_state import State
from a2_agent import Agent
import time


def play(state, agentA, agentB):
    """
    Run a complete Hinger match.
    Use Agent instances for AI players and None for human players.
    Return (score, winner_name) for a win, None for a draw, or the winner's name after an illegal move.
    """
    # 初始化玩家信息，初始分数设定为 100 分
    players = {
        'A': {'agent': agentA, 'name': agentA.name if agentA else "Human_A", 'score': 100},
        'B': {'agent': agentB, 'name': agentB.name if agentB else "Human_B", 'score': 100}
    }

    current_turn = 'A'

    print("=== Hinger match started ===")
    print(state)

    # 交替回合，直到棋盘清空或发生中断
    while True:
        # 检查棋盘上是否还有值为 1 的格子 (活动细胞)
        active_cells = sum(sum(row) for row in state.grid)
        if active_cells == 0:
            print("\nThe board is empty. The match is over.")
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
            print(f"\n{curr['name']}'s turn (score: {curr['score']})")
            # print(f"合法移动提示: {valid_moves}") # 可选：正式演示时可以注释掉这行不提示
            action = input("Enter a move (A-Y) or Z to concede: ").strip().upper()
        else:
            # AI 回合
            print(f"\nAI {curr['name']} is thinking (score: {curr['score']})...")
            time.sleep(1)  # 稍微停顿，让人能看清终端
            action = curr['agent'].next_move(state) # 默认alphabeta策略
            if action is None:
                action = 'Z'  # 如果 AI 实在没地方走，执行认输
            print(f"AI chose {action}")

        # ---------------- 判决与结算阶段 ----------------

        # 1. 检测非法移动 (如输错字母、下在空格子上等)
        if action not in valid_moves or len(action) != 1:
            print(f"\nIllegal move: '{action}' is unavailable on the current board.")
            print(f"Illegal move forfeits the match. Winner: {opp['name']}")
            return opp['name']

        # 2. 检测 Z 认输动作
        if action == 'Z':
            print(f"\n{curr['name']} played Z and conceded.")
            print(f"Winner: {opp['name']}")
            return (opp['score'], opp['name'])

        # 3. 执行正常落子，获取扣分和加分
        cost, bonus = state.move(action)
        curr['score'] = curr['score'] - cost + bonus

        print(f"Move {action}: cost {cost}, bonus {bonus}")
        print(
            f"Score: {players['A']['name']} {players['A']['score']} | {players['B']['name']} {players['B']['score']}")
        print("-" * 15)
        print(state)

        # 切换到对手回合
        current_turn = opp_turn

    # ---------------- 游戏自然结束判定 ----------------
    print("\n=== Final scores ===")
    scoreA = players['A']['score']
    scoreB = players['B']['score']
    nameA = players['A']['name']
    nameB = players['B']['name']

    print(f"{nameA}: {scoreA} points")
    print(f"{nameB}: {scoreB} points")

    if scoreA > scoreB:
        print(f"Winner: {nameA}")
        return (scoreA, nameA)
    elif scoreB > scoreA:
        print(f"Winner: {nameB}")
        return (scoreB, nameB)
    else:
        print("The match ends in a draw.")
        return None


def tester():
    """Exercise the game loop with different player types."""
    print("=== Hinger game lobby ===")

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

    print("Choose a game mode:")
    print("1. Human vs AI")
    print("2. AI vs AI (quick demo)")
    mode = input("Enter 1 or 2: ").strip()

    ai_bot = Agent("Alpha_Bot")

    if mode == '2':
        ai_bot_2 = Agent("Beta_Bot")
        play(board, ai_bot, ai_bot_2)
    else:
        play(board, None, ai_bot)


if __name__ == "__main__":
    tester()