
import numpy as np

def go_group_liberties(board: list, row: int, col: int) -> tuple:
    """
    Returns: a tuple of two sorted coordinate lists: group and liberties.
    """
    board = np.array(board)
    n, m = board.shape

    color = board[row, col]
    visited = set()
    liberties = set()

    def dfs(r, c):
        if (r, c) in visited:
            return

        visited.add((r, c))

        for dr, dc in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
            nr, nc = r + dr, c + dc

            if 0 <= nr < n and 0 <= nc < m:
                if board[nr, nc] == color:
                    dfs(nr, nc)
                elif board[nr, nc] == 0:
                    liberties.add((nr, nc))

    dfs(row, col)

    return sorted(visited), sorted(liberties)
