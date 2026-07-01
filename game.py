"""
game.py
Core Tic-Tac-Toe board state: moves, win detection, draw detection.
No I/O or drawing here — keeps the game rules testable in isolation
from the camera/gesture/UI layers.
"""

WIN_LINES = [
    (0, 1, 2), (3, 4, 5), (6, 7, 8),   # rows
    (0, 3, 6), (1, 4, 7), (2, 5, 8),   # columns
    (0, 4, 8), (2, 4, 6),              # diagonals
]


class TicTacToe:
    def __init__(self):
        self.board = [None] * 9   # each cell: None, "X", or "O"
        self.current_player = "X"
        self.winner = None         # "X", "O", "draw", or None
        self.winning_line = None   # tuple of 3 indices, if won

    def reset(self):
        self.board = [None] * 9
        self.current_player = "X"
        self.winner = None
        self.winning_line = None

    def available_moves(self):
        return [i for i, v in enumerate(self.board) if v is None]

    def is_valid_move(self, index):
        return self.winner is None and 0 <= index < 9 and self.board[index] is None

    def make_move(self, index, player=None):
        """Place player's mark at index. Uses current_player if not
        given. Returns True if the move was applied."""
        if not self.is_valid_move(index):
            return False
        mark = player or self.current_player
        self.board[index] = mark
        self._update_status()
        if self.winner is None:
            self.current_player = "O" if mark == "X" else "X"
        return True

    def _update_status(self):
        for line in WIN_LINES:
            a, b, c = line
            if self.board[a] is not None and self.board[a] == self.board[b] == self.board[c]:
                self.winner = self.board[a]
                self.winning_line = line
                return
        if all(v is not None for v in self.board):
            self.winner = "draw"
            self.winning_line = None

    def is_game_over(self):
        return self.winner is not None

    def copy_board(self):
        return list(self.board)

    def __repr__(self):
        rows = []
        for r in range(3):
            cells = [self.board[r * 3 + c] or "." for c in range(3)]
            rows.append(" ".join(cells))
        return "\n".join(rows)
