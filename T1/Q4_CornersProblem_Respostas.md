# Q4 — Encontrando Todos os Cantos (CornersProblem)

## O Problema

O Pacman precisa passar pelos 4 cantos do labirinto. O desafio principal não é o algoritmo de busca, mas **como representar o estado** de forma que o algoritmo saiba quais cantos já foram visitados.

---

## Representação de Estado escolhida

```python
estado = ((x, y), (v0, v1, v2, v3))
```

- `(x, y)` — posição atual do Pacman
- `(v0, v1, v2, v3)` — tupla de 4 booleanos, um para cada canto, indicando se aquele canto já foi visitado

**Por que esta representação?**
- É minimal: não carrega informação irrelevante (fantasmas, comida extra, etc.)
- É hashável: pode ser usada no conjunto `explored` do algoritmo de busca
- Codifica exatamente o que importa: onde estou e o que já visitei

**Cantos na ordem:** `((1,1), (1,top), (right,1), (right,top))`, onde `top = altura-2` e `right = largura-2`.

---

## Estado inicial

```python
visited = tuple(self.startingPosition == c for c in self.corners)
self._startState = (self.startingPosition, visited)
```

Se o Pacman começa em um canto, ele já é marcado como visitado desde o início.

## Teste de objetivo

```python
def isGoalState(self, state):
    return all(state[1])   # True quando todos os 4 booleanos são True
```

## Transição de estado (getNextState)

```python
def getNextState(self, state, action):
    x, y = state[0]
    dx, dy = Actions.directionToVector(action)
    nextx, nexty = int(x + dx), int(y + dy)
    next_pos = (nextx, nexty)
    # Atualiza visitados: mantém True se já era True, ou marca True se chegou ao canto
    visited = tuple(v or (next_pos == c) for v, c in zip(state[1], self.corners))
    return (next_pos, visited)
```

---

## Observação importante

O enunciado alerta: **não use GameState como estado de busca.** Fazer isso tornaria o espaço de estados gigantesco e o algoritmo lentíssimo. A representação minimal `((x,y), (v0,v1,v2,v3))` mantém o espaço de estados gerenciável: são apenas `largura × altura × 2^4 = largura × altura × 16` estados possíveis.

Com BFS, o `mediumCorners` é resolvido expandindo menos de 2.000 nós.
