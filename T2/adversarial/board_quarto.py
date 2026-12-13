"""
Quarto — tabuleiro 4x4.
Peças: 16 únicas definidas por 4 atributos binários:
  [altura: A/a] [cor: D/d] [forma: R/r] [buraco: H/h]
  Maiúscula = Alto/Dark/Round/Hole, minúscula = Baixo/Light/Square/Solid
"""
from board_game import BoardGame
import itertools

# Gera as 16 peças como tuplas de 4 bits (0/1)
ALL_PIECES = list(itertools.product([0, 1], repeat=4))

ATTRS = [
    ('A', 'a'),  # alto / baixo
    ('D', 'd'),  # escuro / claro
    ('R', 'r'),  # redondo / quadrado
    ('H', 'h'),  # oco / sólido
]

def piece_str(p):
    if p is None:
        return '..'
    return ''.join(ATTRS[i][0] if p[i] else ATTRS[i][1] for i in range(4))


class Quarto(BoardGame):
    """
    Turno 'X' escolhe peça para o oponente jocar; turno 'O' coloca a peça.
    Para simplificar a interface com Minimax/MCTS, compactamos em um único
    turno: o jogador atual escolhe onde colocar a peça_selecionada E qual
    peça passar para o adversário.

    Estado interno:
      board[r][c]      — peça colocada (tupla de 4 bits) ou None
      selected_piece   — peça que o jogador ATUAL deve colocar (None no início)
      remaining_pieces — conjunto de peças ainda não colocadas/selecionadas
      current          — 'X' ou 'O'
    """

    def __init__(self):
        super().__init__(4, 4)
        self.board = [[None] * 4 for _ in range(4)]
        self.selected_piece = None          # peça a ser colocada pelo atual
        self.remaining_pieces = set(ALL_PIECES)
        self.current = 'X'
        self._winner_cache = None
        self._winner_valid = False

    # ------------------------------------------------------------------
    # Movimentos
    # ------------------------------------------------------------------
    def available_moves(self):
        """
        Retorna lista de movimentos válidos.
        Cada movimento é (row, col, next_piece) onde:
          - (row, col) é onde colocar selected_piece (ou None se 1º turno)
          - next_piece é a peça passada ao adversário (ou None na última jogada)
        Se selected_piece is None (1º turno), o atual só escolhe uma peça.
        """
        if self.selected_piece is None:
            # Primeiro turno: só escolhe uma peça para passar
            return [(None, None, p) for p in sorted(self.remaining_pieces)]

        empty_cells = [(r, c) for r in range(4) for c in range(4)
                       if self.board[r][c] is None]
        next_options = sorted(self.remaining_pieces - {self.selected_piece}) or [None]

        moves = []
        for (r, c) in empty_cells:
            for nxt in next_options:
                moves.append((r, c, nxt))
        return moves

    def make_move(self, move):
        row, col, next_piece = move
        self._winner_valid = False

        if row is not None:
            self.board[row][col] = self.selected_piece
            self.remaining_pieces.discard(self.selected_piece)

        if next_piece is not None:
            self.remaining_pieces.discard(next_piece)
        self.selected_piece = next_piece

        self.current = 'O' if self.current == 'X' else 'X'
        return True

    # ------------------------------------------------------------------
    # Condição de vitória
    # ------------------------------------------------------------------
    def _check_line(self, cells):
        """Retorna True se as 4 células compartilham ao menos um atributo."""
        pieces = [self.board[r][c] for r, c in cells]
        if any(p is None for p in pieces):
            return False
        for attr in range(4):
            if len({p[attr] for p in pieces}) == 1:
                return True
        return False

    def winner(self):
        if self._winner_valid:
            return self._winner_cache

        lines = []
        # linhas e colunas
        for i in range(4):
            lines.append([(i, j) for j in range(4)])
            lines.append([(j, i) for j in range(4)])
        # diagonais
        lines.append([(i, i) for i in range(4)])
        lines.append([(i, 3 - i) for i in range(4)])

        winner = None
        for line in lines:
            if self._check_line(line):
                # O vencedor é quem jogou a última peça = o oponente do atual
                winner = 'O' if self.current == 'X' else 'X'
                break

        self._winner_cache = winner
        self._winner_valid = True
        return winner

    def full(self):
        return all(self.board[r][c] is not None for r in range(4) for c in range(4))

    def game_over(self):
        return self.winner() is not None or self.full()

    # ------------------------------------------------------------------
    # Cópia
    # ------------------------------------------------------------------
    def copy(self):
        new = Quarto.__new__(Quarto)
        new.rows, new.cols = self.rows, self.cols
        new.board = [row.copy() for row in self.board]
        new.selected_piece = self.selected_piece
        new.remaining_pieces = self.remaining_pieces.copy()
        new.current = self.current
        new._winner_cache = None
        new._winner_valid = False
        return new

    # ------------------------------------------------------------------
    # Exibição
    # ------------------------------------------------------------------
    def print_board(self):
        header = "     " + "  ".join(str(c) for c in range(4))
        print(header)
        print("   +" + "------+" * 4)
        for r in range(4):
            row_str = f" {r} |"
            for c in range(4):
                p = self.board[r][c]
                row_str += f" {piece_str(p)} |"
            print(row_str)
        print("   +" + "------+" * 4)
        if self.selected_piece is not None:
            print(f"Peça a colocar: {piece_str(self.selected_piece)}")
        rem = sorted(self.remaining_pieces)
        print(f"Peças restantes ({len(rem)}): {[piece_str(p) for p in rem]}")
