# Item 1 — Busca Adversarial: Quarto

## Regras do Jogo

O Quarto é jogado em um tabuleiro 4×4 com **16 peças únicas**. Cada peça é definida por 4 atributos binários:

| Atributo | Valor 1 (maiúscula) | Valor 0 (minúscula) |
|----------|---------------------|---------------------|
| Altura   | A — Alto            | a — Baixo           |
| Cor      | D — Escuro          | d — Claro           |
| Forma    | R — Redondo         | r — Quadrado        |
| Oco      | H — Oco             | h — Sólido          |

O objetivo é formar uma **linha de 4 peças** (linha, coluna ou diagonal) que compartilhem **pelo menos um atributo** em comum.

A mecânica especial do Quarto: **você não escolhe onde jogar a sua peça — você escolhe qual peça o adversário vai jogar**. Isso cria uma camada extra de estratégia: é preciso pensar tanto em criar ameaças quanto em evitar dar ao adversário uma peça perigosa.

---

## Implementação — `board_quarto.py`

### Representação das peças

```python
ALL_PIECES = list(itertools.product([0, 1], repeat=4))  # 16 tuplas de 4 bits
```

Cada peça é uma tupla como `(1, 0, 1, 0)` → Alto, Claro, Redondo, Sólido → `"ADRh"`.

### Estado interno da classe `Quarto`

```python
self.board            # matriz 4×4 — peça colocada ou None
self.selected_piece   # peça que o jogador ATUAL deve colocar
self.remaining_pieces # conjunto de peças ainda não usadas
self.current          # 'X' ou 'O'
```

### Movimentos — `available_moves()`

Para encaixar na interface do Minimax e MCTS existentes, **o movimento foi compactado em uma tupla `(row, col, next_piece)`**:

- `(row, col)` → onde colocar a `selected_piece`
- `next_piece` → qual peça passar ao adversário

No **primeiro turno**, como ainda não há peça selecionada, o movimento é `(None, None, next_piece)` — o jogador só escolhe uma peça para passar.

```python
def available_moves(self):
    if self.selected_piece is None:
        # 1º turno: só escolhe peça para passar
        return [(None, None, p) for p in sorted(self.remaining_pieces)]

    empty_cells = [(r, c) for r in range(4) for c in range(4)
                   if self.board[r][c] is None]
    next_options = sorted(self.remaining_pieces - {self.selected_piece}) or [None]

    moves = []
    for (r, c) in empty_cells:
        for nxt in next_options:
            moves.append((r, c, nxt))
    return moves
```

### Condição de vitória — `winner()`

São verificadas **10 linhas** (4 rows + 4 colunas + 2 diagonais). Para cada linha, `_check_line()` verifica se as 4 peças compartilham algum atributo — isso é feito checando se o conjunto de valores de cada atributo tem tamanho 1:

```python
def _check_line(self, cells):
    pieces = [self.board[r][c] for r, c in cells]
    if any(p is None for p in pieces):
        return False
    for attr in range(4):
        if len({p[attr] for p in pieces}) == 1:  # todas iguais nesse atributo
            return True
    return False
```

O vencedor é o **oponente do jogador atual** (quem acabou de jogar a última peça).

### Cópia do estado — `copy()`

Necessária para o Minimax e MCTS explorarem ramos sem modificar o estado real. Faz cópia profunda do tabuleiro e do conjunto de peças restantes.

---

## Agente Minimax — `play_quarto.py`

### Heurística de avaliação

A função `evaluate_quarto()` percorre as 10 linhas e pontua cada uma pela presença de peças com atributos em comum:

```python
# Para cada linha, para cada atributo:
# se todas as peças preenchidas concordam nesse atributo:
if len(vals) == 1:
    if len(filled) == 3:  score += 80   # ameaça imediata (3 peças + 1 vazia)
    elif len(filled) == 2: score += 10  # ameaça em desenvolvimento
    elif len(filled) == 1: score += 2   # início de linha
```

Isso guia o agente a:
1. **Criar ameaças** — colocar peças que acumulam atributos em comum
2. **Bloquear ameaças** — o Minimax minimiza o score do adversário, que usa a mesma heurística

O Minimax é chamado com **profundidade 3**, alternando entre maximizar (agente) e minimizar (adversário).

### Limitações do Minimax no Quarto

O fator de ramificação é alto — até 15 peças disponíveis × 15 células vazias = ~225 movimentos por turno. Por isso a profundidade é limitada a 3, e a heurística é fundamental para compensar a busca incompleta.

---

## Agente MCTS — `play_quarto.py`

O MCTS original (`mcts.py`) é reutilizado **sem nenhuma modificação**, pois `Quarto` implementa exatamente a mesma interface que Connect Four e Tic-Tac-Toe:

```
available_moves() / make_move() / game_over() / winner() / copy()
```

### Política de simulação

Rollouts **aleatórios** até o fim do jogo (`random.choice` sobre `available_moves()`), com backpropagation via **UCB1** para balancear exploração e aproveitamento. São executadas **300 iterações** por jogada.

---

## Comparação entre Minimax e MCTS

| Aspecto | Minimax (prof. 3) | MCTS (300 iterações) |
|---|---|---|
| **Estratégia** | Busca exaustiva com heurística | Simulações aleatórias com UCB1 |
| **Velocidade** | Mais lento (ramificação alta) | Mais rápido por jogada |
| **Qualidade** | Mais consistente — heurística capta estrutura do jogo | Mais fraco — rollouts aleatórios não captam bem a mecânica de "passar peças" |
| **Limitação principal** | Profundidade reduzida por branching alto | Poucas iterações para um jogo tão estratégico |

**Observação:** No Quarto, a decisão de *qual peça passar* é tão importante quanto *onde colocar*. Rollouts aleatórios raramente capturam isso, o que enfraquece o MCTS. O Minimax, com a heurística de atributos compartilhados, lida melhor com essa dimensão estratégica.

**Sugestão de melhoria:** Para o MCTS, usar uma política de simulação guiada (ex: evitar dar ao adversário peças que completam atributos em linhas abertas) em vez de rollout aleatório puro.

---

## Como executar

```bash
# Jogar contra o Minimax
python play_quarto.py --algo minimax

# Jogar contra o MCTS
python play_quarto.py --algo mcts
```
