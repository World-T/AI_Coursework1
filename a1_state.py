# Group:
# Student IDs:
# CMP-6058A-26-SEM1-A
# LI Baohong：100564842
# YONG Zian：100567845
# SUN Bomin：100567853
# DING Sibo：100565862

class State:
    size = 5  # Hinger 游戏棋盘大小为 5x5

    def __init__(self, grid):
        """
        参数 grid：表示棋盘的二维列表 (5x5 矩阵)。
        如果 grid 为 None，则初始化一个全为 0 (空) 的棋盘。
        """
        if grid is None:
            self.grid = [[0 for _ in range(State.size)] for _ in range(State.size)]
        else:
            self.grid = [row[:] for row in grid]  # 深拷贝，避免修改原棋盘

    def __str__(self):
        """返回棋盘的字符串表示 (无边框矩阵)"""
        out = []
        for row in self.grid:
            out.append(' '.join(str(cell) for cell in row))
        return '\n'.join(out)

    def numRegions(self):
        """
        计算并返回当前棋盘上的活动区域 (Active Regions) 数量
        使用深度优先搜索 (DFS) 找寻连通图块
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
        """返回当前状态下 Hinger (铰链点) 的数量"""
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
        执行给定的动作 (A-Y)，将对应位置设为 0
        返回该步的 (cost, bonus)。
        如果是特殊动作 'Z' (投降)，返回 (0, 0)
        """
        if action == 'Z':
            return 0, 0

        # 根据 A-Y 字母计算对应的行列坐标，ord(action) - ord('A')：把字母转换成从 0 开始的编号。A 是 0，B 是 1
        r = (ord(action) - ord('A')) // State.size # State.size：用编号除以棋盘宽度 5，取整数商，得到行号 r
        c = (ord(action) - ord('A')) % State.size # 用编号除以棋盘宽度 5，取余数，得到列号 c

        if self.grid[r][c] == 0:
            raise ValueError(f"Invalid move: Cell {action} at ({r},{c}) is already empty.")

        # 1. 计算 Cost (相邻为 1 的格子数量)
        cost = 0
        for dr in [-1, 0, 1]:
            for dc in [-1, 0, 1]:
                if dr == 0 and dc == 0:
                    continue
                nr, nc = r + dr, c + dc
                if 0 <= nr < State.size and 0 <= nc < State.size:
                    if self.grid[nr][nc] == 1:
                        cost += 1

        # 2. 判断是否是 Hinger 以计算 Bonus
        current_regions = self.numRegions()
        self.grid[r][c] = 0  # 实际执行移除
        new_regions = self.numRegions()

        bonus = 100 if new_regions > current_regions else 0

        return cost, bonus

    def successors(self):
        """
        生成器方法：利用 yield 返回所有只需一步就能到达的合法状态
        返回格式为：(执行的字母动作, 产生的新 State 对象)
        """
        for r in range(State.size):
            for c in range(State.size):
                if self.grid[r][c] == 1:
                    action = chr(ord('A') + r * State.size + c)
                    new_state = State(self.grid)  # 重新初始化一个独立深拷贝的状态
                    new_state.move(action)  # 在新状态中落子
                    yield action, new_state


def tester():
    """测试模块：验证逻辑是否与作业说明一致，仅在直接运行此文件时触发"""
    print("--- 1. 初始化并测试 State s1 ---")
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
    print(f"当前连通区域数 (应为2): {sa.numRegions()}")
    print(f"当前 Hinger 数: {sa.numHingers()}")

    print("\n--- 2. 模拟 Alice 执行操作 'Y' (变成 s2) ---")
    cost, bonus = sa.move('Y')
    print(f"Alice 移动 'Y', Cost扣除: {cost} (应为2), Bonus奖励: {bonus} (应为0)")
    print("State s2:")
    print(sa)
    print(f"当前连通区域数 (应为2): {sa.numRegions()}")
    print(f"当前 Hinger 数 (大于0说明存在Hinger): {sa.numHingers()}")

    print("\n--- 3. 模拟 Bob 执行操作 'M' (变成 s3) ---")
    cost, bonus = sa.move('M')
    print(f"Bob 移动 'M', Cost扣除: {cost} (应为3), Bonus奖励: {bonus} (应为100)")
    print("State s3:")
    print(sa)
    print(f"当前连通区域数 (应为3): {sa.numRegions()}")

    print("\n--- 4. 测试 yield successors() 生成器 ---")
    count = 0
    for action, next_state in sa.successors():
        count += 1
    print(f"State s3 当前还可以进行 {count} 种合法的走法。")


if __name__ == '__main__':
    tester()