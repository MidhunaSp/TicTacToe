"""
main.py
Hand-Gesture Tic-Tac-Toe - entry point.

You play "X", the AI plays "O". Point your index finger at a cell and
hold it there (dwell) for a moment to place your mark. The AI replies
immediately using a minimax search, so it never loses.

Controls:
  r          - restart the game
  1 / 2 / 3  - set AI difficulty (easy / medium / hard)
  l          - toggle hand landmark overlay
  q / ESC    - quit
"""

import argparse
import sys
import time

import cv2

from game import TicTacToe
from ai import choose_move
from hand_detector import HandDetector, FPSCounter

DWELL_TIME = 0.8          # seconds of hover required to place a mark
CELL_MARGIN = 40          # px from top for the board
AI_MOVE_DELAY = 0.4       # small pause so the AI's move feels intentional


def parse_args():
    p = argparse.ArgumentParser(description="Hand-Gesture Tic-Tac-Toe")
    p.add_argument("--camera", type=int, default=0, help="Camera index")
    p.add_argument("--difficulty", choices=["easy", "medium", "hard"], default="hard")
    return p.parse_args()


class Board:
    """Screen-space layout for the 3x3 grid and hit-testing helpers."""

    def __init__(self, frame_w, frame_h):
        size = min(frame_w, frame_h) - 2 * CELL_MARGIN - 60
        self.size = size
        self.cell = size // 3
        self.x0 = (frame_w - size) // 2
        self.y0 = CELL_MARGIN + 60

    def cell_at(self, px, py):
        if not (self.x0 <= px < self.x0 + 3 * self.cell and
                self.y0 <= py < self.y0 + 3 * self.cell):
            return None
        c = (px - self.x0) // self.cell
        r = (py - self.y0) // self.cell
        return int(r * 3 + c)

    def cell_center(self, index):
        r, c = divmod(index, 3)
        x = self.x0 + c * self.cell + self.cell // 2
        y = self.y0 + r * self.cell + self.cell // 2
        return x, y

    def draw_grid(self, frame):
        for i in range(1, 3):
            cv2.line(frame, (self.x0 + i * self.cell, self.y0),
                      (self.x0 + i * self.cell, self.y0 + self.size), (200, 200, 200), 3)
            cv2.line(frame, (self.x0, self.y0 + i * self.cell),
                      (self.x0 + self.size, self.y0 + i * self.cell), (200, 200, 200), 3)
        cv2.rectangle(frame, (self.x0, self.y0), (self.x0 + self.size, self.y0 + self.size), (200, 200, 200), 3)

    def draw_mark(self, frame, index, mark, color=None):
        cx, cy = self.cell_center(index)
        pad = int(self.cell * 0.28)
        if mark == "X":
            col = color or (60, 130, 255)
            cv2.line(frame, (cx - pad, cy - pad), (cx + pad, cy + pad), col, 6)
            cv2.line(frame, (cx - pad, cy + pad), (cx + pad, cy - pad), col, 6)
        elif mark == "O":
            col = color or (60, 220, 130)
            cv2.circle(frame, (cx, cy), pad, col, 6)

    def draw_hover(self, frame, index, progress):
        if index is None:
            return
        cx, cy = self.cell_center(index)
        overlay = frame.copy()
        cv2.rectangle(
            overlay,
            (self.x0 + (index % 3) * self.cell, self.y0 + (index // 3) * self.cell),
            (self.x0 + (index % 3) * self.cell + self.cell, self.y0 + (index // 3) * self.cell + self.cell),
            (60, 130, 255), cv2.FILLED,
        )
        cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
        if progress > 0:
            radius = int(self.cell * 0.35)
            angle = int(360 * progress)
            cv2.ellipse(frame, (cx, cy), (radius, radius), -90, 0, angle, (0, 255, 0), 4)

    def draw_winning_line(self, frame, line):
        if not line:
            return
        a, c = line[0], line[2]
        p1 = self.cell_center(a)
        p2 = self.cell_center(c)
        cv2.line(frame, p1, p2, (0, 255, 255), 6)


def draw_text_center(frame, text, y, scale=1.0, color=(255, 255, 255), thickness=2):
    fw = frame.shape[1]
    size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0]
    x = (fw - size[0]) // 2
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def main():
    args = parse_args()
    difficulty = args.difficulty

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        print("ERROR: Could not open camera. Check --camera index or permissions.")
        sys.exit(1)

    ok, sample = cap.read()
    if not ok:
        print("ERROR: Could not read from camera.")
        sys.exit(1)
    frame_h, frame_w = sample.shape[:2]

    detector = HandDetector()
    fps_counter = FPSCounter()
    board_ui = Board(frame_w, frame_h)

    game = TicTacToe()
    HUMAN_MARK, AI_MARK = "X", "O"

    show_landmarks = True
    dwell_cell = None
    dwell_start = None
    ai_move_pending_at = None

    print("=" * 60)
    print("Hand-Gesture Tic-Tac-Toe running.")
    print("Point at a cell and hold to place your X. AI plays O.")
    print("r: restart | 1/2/3: difficulty | l: landmarks | q: quit")
    print("=" * 60)

    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        frame = cv2.flip(frame, 1)

        hands = detector.process(frame)
        if show_landmarks:
            detector.draw_landmarks(frame, hands)

        index_tip = hands[0].index_tip_px() if hands else None

        # ---- Human turn: dwell-to-select ----
        is_human_turn = (game.current_player == HUMAN_MARK) and not game.is_game_over()
        hover_cell = None
        hover_progress = 0.0

        if is_human_turn and index_tip is not None:
            cell = board_ui.cell_at(*index_tip)
            if cell is not None and game.is_valid_move(cell):
                hover_cell = cell
                if dwell_cell != cell:
                    dwell_cell = cell
                    dwell_start = time.time()
                elapsed = time.time() - dwell_start
                hover_progress = min(elapsed / DWELL_TIME, 1.0)
                if elapsed >= DWELL_TIME:
                    game.make_move(cell, HUMAN_MARK)
                    dwell_cell = None
                    dwell_start = None
                    if not game.is_game_over():
                        ai_move_pending_at = time.time() + AI_MOVE_DELAY
            else:
                dwell_cell = None
                dwell_start = None
        else:
            dwell_cell = None
            dwell_start = None

        # ---- AI turn ----
        if (game.current_player == AI_MARK and not game.is_game_over()
                and ai_move_pending_at is not None and time.time() >= ai_move_pending_at):
            mv = choose_move(game.board, AI_MARK, HUMAN_MARK, difficulty=difficulty)
            if mv is not None:
                game.make_move(mv, AI_MARK)
            ai_move_pending_at = None

        # ---- Draw ----
        board_ui.draw_grid(frame)
        for i, mark in enumerate(game.board):
            if mark:
                board_ui.draw_mark(frame, i, mark)
        board_ui.draw_hover(frame, hover_cell, hover_progress)
        board_ui.draw_winning_line(frame, game.winning_line)

        draw_text_center(frame, "HAND-GESTURE TIC-TAC-TOE", 40, 0.9, (0, 255, 255), 2)

        if game.winner == "draw":
            draw_text_center(frame, "DRAW! Press 'r' to play again", frame_h - 30, 0.8, (255, 255, 0), 2)
        elif game.winner == HUMAN_MARK:
            draw_text_center(frame, "YOU WIN! Press 'r' to play again", frame_h - 30, 0.9, (0, 255, 0), 2)
        elif game.winner == AI_MARK:
            draw_text_center(frame, "AI WINS! Press 'r' to play again", frame_h - 30, 0.9, (0, 0, 255), 2)
        else:
            turn_text = "Your turn (X) - hold finger on a cell" if is_human_turn else "AI thinking..."
            draw_text_center(frame, turn_text, frame_h - 30, 0.7, (255, 255, 255), 2)

        if index_tip:
            cv2.circle(frame, index_tip, 8, (0, 255, 0), cv2.FILLED)

        if fps_counter:
            fps = fps_counter.tick()
            cv2.putText(frame, f"FPS: {fps:.0f}", (frame_w - 140, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.putText(
            frame, f"Difficulty: {difficulty} (1/2/3)  r: restart  l: landmarks  q: quit",
            (20, frame_h - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 2, cv2.LINE_AA,
        )

        cv2.imshow("Hand-Gesture Tic-Tac-Toe", frame)
        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), 27):
            break
        elif key == ord("r"):
            game.reset()
            dwell_cell, dwell_start, ai_move_pending_at = None, None, None
        elif key == ord("l"):
            show_landmarks = not show_landmarks
        elif key == ord("1"):
            difficulty = "easy"
        elif key == ord("2"):
            difficulty = "medium"
        elif key == ord("3"):
            difficulty = "hard"

    detector.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
