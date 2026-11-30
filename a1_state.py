#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

Includes a State class for Task 1

@author: Group C01 (100564842, 100567845, 100567853, and 100565862)
@date:   15/10/2026

"""

class State:
    size = 5  # Hinger 游戏棋盘大小为 5x5

    def __init__(self, grid):
        """
        The grid parameter is a 5-by-5 list of lists.
        If grid is None, initialise an empty board with all cells set to zero.
        """
        if grid is None:
            self.grid = []

            for row_number in range(State.size):
                row = []

                for column_number in range(State.size):
                    row.append(0)

                self.grid.append(row)
        else:
            self.grid = []

            for row in grid:
                new_row = []

                for cell in row:
                    new_row.append(cell)

                self.grid.append(new_row) # 深拷贝，避免外部修改影响内部状态

    def __str__(self):
        """Return the board as a matrix without borders."""
        out = []
        for row in self.grid:
            out.append(' '.join(str(cell) for cell in row))
        return '\n'.join(out)

    def numRegions(self):
        """
        Count the active regions on the current board.
        Use depth-first search (DFS) to find the connected components.
        """
        visited = set()
        regions = 0

        for r in range(State.size):
            for c in range(State.size):
                if self.grid[r][c] == 1 and (r, c) not in visited:
                    regions += 1
                    # 发现新区域，用 DFS 扫描出这片区域的所有格子
                    stack = [(r, c)]
                    visited.add((r, c))
                    while stack:
                        curr_r, curr_c = stack.pop()
                        # 遍历周围8个方向 (水平、垂直、对角线)
                        for dr in [-1, 0, 1]:
                            for dc in [-1, 0, 1]:
                                if dr == 0 and dc == 0:
                                    continue
                                nr, nc = curr_r + dr, curr_c + dc
                                if 0 <= nr < State.size and 0 <= nc < State.size:
                                    if self.grid[nr][nc] == 1 and (nr, nc) not in visited:
                                        visited.add((nr, nc))
                                        stack.append((nr, nc))
        return regions

    def numHingers(self):
        """Return the number of hinger cells in the current state."""
        hingers = 0
        current_regions = self.numRegions()

        for r in range(State.size):
            for c in range(State.size):
                if self.grid[r][c] == 1:
                    # 预演：假设我们移除了这个点
                    self.grid[r][c] = 0
                    # 如果移除后区域数量变多了，说明它是 Hinger
                    if self.numRegions() > current_regions:
                        hingers += 1
                    # 恢复原状
                    self.grid[r][c] = 1
        return hingers

    def move(self, action):
        """
        Apply the given move (A-Y) by setting the corresponding cell to zero.
        Return the move's (cost, bonus).
        Return (0, 0) for the special concession move 'Z'.
        """
        if action == 'Z':
            return 0, 0

        letters = ["ABCDE", "FGHIJ", "KLMNO", "PQRST", "UVWXY"]

        r = -1
        c = -1
        for row, row_letters in enumerate(letters):
            if action in row_letters:
                r = row
                c = row_letters.index(action)
                break

        # 只有找到对应位置且格子里是 1，才执行操作
        if r != -1 and c != -1 and self.grid[r][c] == 1:
            # 1. 计算 Cost (相邻为 1 的格子数量)
            cost = 0
            for dr in [-1, 0, 1]: # delta row
                for dc in [-1, 0, 1]: # delta column
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc # new row, new column
                    if 0 <= nr < State.size and 0 <= nc < State.size:
                        if self.grid[nr][nc] == 1:
                            cost += 1

            # 2. 判断是否是 Hinger 以计算 Bonus
            current_regions = self.numRegions()
            self.grid[r][c] = 0  # 实际执行移除
            new_regions = self.numRegions()

            bonus = 100 if new_regions > current_regions else 0

            return cost, bonus

        # 如果位置无效或者该格子已经是 0，不执行操作，返回 (0, 0)
        return 0, 0

    def successors(self):
        """
        Yield all legal states reachable in one move.
        Each result is a pair of the move letter and the new State object.
        """
        letters = ["ABCDE", "FGHIJ", "KLMNO", "PQRST", "UVWXY"]
        for r in range(State.size):
            for c in range(State.size):
                if self.grid[r][c] == 1:
                    action = letters[r][c]
                    new_state = State(self.grid)  # 重新初始化一个独立深拷贝的状态
                    new_state.move(action)  # 在新状态中落子
                    yield action, new_state
                    # print(f"生成 successor: 动作 {action} -> 新状态:\n{new_state}\n") # 调试输出


def tester():
    """Check the rules against the coursework example when run directly."""
    print("--- 1. Initialise and test State s1 ---")
    s1_grid = [
        [1, 1, 0, 0, 1],
        [1, 1, 0, 0, 0],
        [0, 0, 1, 1, 1],
        [0, 0, 0, 1, 1],
        [0, 0, 0, 0, 1]
    ]
    sa = State(s1_grid)
    print("State s1:")
    print(sa)
    print(f"Active regions (expected 2): {sa.numRegions()}")
    print(f"Hinger count: {sa.numHingers()}")

    print("\n--- 2. Alice plays 'Y' to reach s2 ---")
    cost, bonus = sa.move('Y')
    print(f"Alice plays 'Y': cost {cost} (expected 2), bonus {bonus} (expected 0)")
    print("State s2:")
    print(sa)
    print(f"Active regions (expected 2): {sa.numRegions()}")
    print(f"Hinger count (expected at least 1): {sa.numHingers()}")

    print("\n--- 3. Bob plays 'M' to reach s3 ---")
    cost, bonus = sa.move('M')
    print(f"Bob plays 'M': cost {cost} (expected 3), bonus {bonus} (expected 100)")
    print("State s3:")
    print(sa)
    print(f"Active regions (expected 3): {sa.numRegions()}")

    print("\n--- 4. Test the successors() generator ---")
    count = 0
    for action, next_state in sa.successors():
        count += 1
    print(f"State s3 has {count} legal moves.")


if __name__ == '__main__':
    tester()