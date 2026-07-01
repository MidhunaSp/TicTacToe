"""
ai.py
Unbeatable Tic-Tac-Toe AI using minimax with alpha-beta pruning, plus
an optional "easy" mode that occasionally picks a random move so the
game is actually winnable by a human.

Usage:
    move = choose_move(board, ai_mark, human_mark, difficulty="hard")
"""

import random

from game import WIN_LINES


def _winner_of(board):
    for a, b, c in WIN_LINES:
        if board[a] is not None and board[a] == board[b] == board[c]:
            return board[a]
    if all(v is not None for v in board):
        return "draw"
    return None


def _minimax(board, mark, ai_mark, human_mark, depth, alpha, beta):
    result = _winner_of(board)
    if result is not None:
        if result == ai_mark:
            return 10 - depth
        elif result == human_mark:
            return depth - 10
        else:
            return 0

    moves = [i for i, v in enumerate(board) if v is None]

    if mark == ai_mark:
        best = -float("inf")
        for m in moves:
            board[m] = mark
            score = _minimax(board, human_mark, ai_mark, human_mark, depth + 1, alpha, beta)
            board[m] = None
            best = max(best, score)
            alpha = max(alpha, best)
            if beta <= alpha:
                break
        return best
    else:
        best = float("inf")
        for m in moves:
            board[m] = mark
            score = _minimax(board, ai_mark, ai_mark, human_mark, depth + 1, alpha, beta)
            board[m] = None
            best = min(best, score)
            beta = min(beta, best)
            if beta <= alpha:
                break
        return best


def choose_move(board, ai_mark, human_mark, difficulty="hard"):
    """Return the index (0-8) the AI should play.

    difficulty:
        "hard"   - optimal play via minimax (unbeatable)
        "medium" - optimal play 70% of the time, random otherwise
        "easy"   - always random (good for teaching kids the gesture UI)
    """
    available = [i for i, v in enumerate(board) if v is None]
    if not available:
        return None

    if difficulty == "easy":
        return random.choice(available)

    if difficulty == "medium" and random.random() > 0.7:
        return random.choice(available)

    best_score = -float("inf")
    best_moves = []
    working_board = list(board)

    for m in available:
        working_board[m] = ai_mark
        score = _minimax(working_board, human_mark, ai_mark, human_mark, 1, -float("inf"), float("inf"))
        working_board[m] = None
        if score > best_score:
            best_score = score
            best_moves = [m]
        elif score == best_score:
            best_moves.append(m)

    # Among equally good moves, prefer the center, then corners, then
    # edges -- purely cosmetic, makes the AI feel a bit more natural.
    preference = [4, 0, 2, 6, 8, 1, 3, 5, 7]
    best_moves.sort(key=lambda i: preference.index(i))
    return best_moves[0]
