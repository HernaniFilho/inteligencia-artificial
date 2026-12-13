"""
Quarto — interface de linha de comando.
Uso:
  python play_quarto.py --algo mcts
  python play_quarto.py --algo minimax
"""

import argparse
import time

from colorama import Fore, Style, init

init(autoreset=True)

from board_quarto import ALL_PIECES, ATTRS, Quarto, piece_str
from mcts import mcts


# ──────────────────────────────────────────────
# Heurística para Minimax
# ──────────────────────────────────────────────
def _line_score(pieces):
    filled = [p for p in pieces if p is not None]
    if len(filled) == 0:
        return 0
    empty_count = 4 - len(filled)
    score = 0
    for attr in range(4):
        vals = {p[attr] for p in filled}
        if len(vals) == 1:
            if len(filled) == 3 and empty_count == 1:
                score += 80  # ameaça imediata
            elif len(filled) == 2:
                score += 10
            elif len(filled) == 1:
                score += 2
    return score


def evaluate_quarto(board, player):
    lines = []
    for i in range(4):
        lines.append([(i, j) for j in range(4)])
        lines.append([(j, i) for j in range(4)])
    lines.append([(i, i) for i in range(4)])
    lines.append([(i, 3 - i) for i in range(4)])
    score = 0
    for line in lines:
        pieces = [board[r][c] for r, c in line]
        score += _line_score(pieces)
    return score


# ──────────────────────────────────────────────
# Minimax com Alpha-Beta Pruning
# ──────────────────────────────────────────────
def _alphabeta(game, depth, alpha, beta, maximizing, player):
    winner = game.winner()
    if winner == player:
        return 10000
    elif winner and winner != player:
        return -10000
    elif game.full() or depth == 0:
        return evaluate_quarto(game.board, player)

    if maximizing:
        best = float("-inf")
        for move in game.available_moves():
            new_game = game.copy()
            new_game.make_move(move)
            val = _alphabeta(new_game, depth - 1, alpha, beta, False, player)
            best = max(best, val)
            alpha = max(alpha, best)
            if beta <= alpha:
                break  # poda beta
        return best
    else:
        best = float("inf")
        for move in game.available_moves():
            new_game = game.copy()
            new_game.make_move(move)
            val = _alphabeta(new_game, depth - 1, alpha, beta, True, player)
            best = min(best, val)
            beta = min(beta, best)
            if beta <= alpha:
                break  # poda alpha
        return best


def best_move_minimax(game, depth=2):
    player = game.current
    best_score = float("-inf")
    move_choice = None
    for move in game.available_moves():
        new_game = game.copy()
        new_game.make_move(move)
        score = _alphabeta(
            new_game, depth - 1, float("-inf"), float("inf"), False, player
        )
        if score > best_score:
            best_score = score
            move_choice = move
    return move_choice


# ──────────────────────────────────────────────
# Helpers de entrada do humano
# ──────────────────────────────────────────────
def _pick_piece(remaining):
    rem = sorted(remaining)
    print("\nPeças disponíveis:")
    for i, p in enumerate(rem):
        print(f"  {i:2d}: {piece_str(p)}  {p}")
    while True:
        try:
            idx = int(input("Escolha o índice da peça para passar ao oponente: "))
            if 0 <= idx < len(rem):
                return rem[idx]
        except ValueError:
            pass
        print("Índice inválido.")


def _pick_cell(board):
    empty = [(r, c) for r in range(4) for c in range(4) if board[r][c] is None]
    print(f"Células vazias: {empty}")
    while True:
        try:
            r = int(input("Linha (0-3): "))
            c = int(input("Coluna (0-3): "))
            if (r, c) in empty:
                return r, c
        except ValueError:
            pass
        print("Célula inválida.")


# ──────────────────────────────────────────────
# Loop principal
# ──────────────────────────────────────────────
def play(algorithm: str):
    game = Quarto()
    human = input("Escolha seu lado (X ou O): ").strip().upper()
    assert human in ("X", "O"), "Lado inválido."
    ai = "O" if human == "X" else "X"

    print("\nAtributos das peças: [Altura: A/a] [Cor: D/d] [Forma: R/r] [Oco: H/h]")
    print(
        "Maiúscula = Alto/Escuro/Redondo/Oco  |  minúscula = Baixo/Claro/Quadrado/Sólido\n"
    )

    while not game.game_over():
        game.print_board()
        print(f"\nTurno de: {game.current}")

        if game.current == human:
            if game.selected_piece is None:
                next_p = _pick_piece(game.remaining_pieces)
                move = (None, None, next_p)
            else:
                print(f"Coloque a peça: {piece_str(game.selected_piece)}")
                r, c = _pick_cell(game.board)
                rem_after = game.remaining_pieces - {game.selected_piece}
                next_p = _pick_piece(rem_after) if rem_after else None
                move = (r, c, next_p)
            game.make_move(move)
        else:
            print("IA pensando...")
            t0 = time.time()
            if algorithm == "mcts":
                move = mcts(game, iterations=500)
            else:
                move = best_move_minimax(game, depth=2)
            print(f"IA jogou {move} em {time.time() - t0:.1f}s")
            game.make_move(move)
            time.sleep(0.3)

    game.print_board()
    winner = game.winner()
    if winner == human:
        print(Fore.GREEN + "\nVocê venceu!")
    elif winner == ai:
        print(Fore.RED + "\nA IA venceu.")
    else:
        print(Fore.CYAN + "\nEmpate.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Quarto com IA (MCTS ou Minimax)")
    parser.add_argument("--algo", "-a", choices=["mcts", "minimax"], required=True)
    args = parser.parse_args()
    play(args.algo)
