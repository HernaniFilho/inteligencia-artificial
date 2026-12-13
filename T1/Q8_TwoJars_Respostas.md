# Q8 — Problema dos Dois Jarros (TwoJars)

## O Problema

Dados um jarro de 4 litros (J4) e um jarro de 3 litros (J3), e uma fonte de água ilimitada: como obter exatamente **2 litros** no J4?

---

## Modelagem como Problema de Busca

| Componente | Definição |
|---|---|
| **Estado** | `{"J4": v4, "J3": v3}` — volumes atuais nos jarros |
| **Estado inicial** | Qualquer configuração (gerada aleatoriamente no teste) |
| **Objetivo** | `J4 == 2` |
| **Ações** | fillJ3, fillJ4, emptyJ3, emptyJ4, pourJ3intoJ4, pourJ4intoJ3 |
| **Custo** | 1 por operação |

---

## Implementação dos métodos

### `isGoal`
```python
def isGoal(self):
    return self.jars["J4"] == 2
```

### `legalMoves`
Verifica a precondição de cada ação antes de adicioná-la:

```python
def legalMoves(self):
    moves = []
    j4, j3 = self.jars["J4"], self.jars["J3"]
    if j3 < 3:              moves.append('fillJ3')       # só enche se não está cheio
    if j4 < 4:              moves.append('fillJ4')       # só enche se não está cheio
    if j3 > 0 and j4 < 4:  moves.append('pourJ3intoJ4') # só despeja se tem água e cabe
    if j4 > 0 and j3 < 3:  moves.append('pourJ4intoJ3') # só despeja se tem água e cabe
    if j3 > 0:              moves.append('emptyJ3')      # só esvazia se tem água
    if j4 > 0:              moves.append('emptyJ4')      # só esvazia se tem água
    return moves
```

### `result`
Retorna um **novo** estado (não modifica o atual). Para transferências, usa `min` para calcular o volume máximo transferível:

```python
def result(self, move):
    j4, j3 = self.jars["J4"], self.jars["J3"]
    if move == 'fillJ3':        return TwoJarsState((j4, 3))
    elif move == 'fillJ4':      return TwoJarsState((4, j3))
    elif move == 'emptyJ3':     return TwoJarsState((j4, 0))
    elif move == 'emptyJ4':     return TwoJarsState((0, j3))
    elif move == 'pourJ3intoJ4':
        amount = min(j3, 4 - j4)   # quanto cabe em J4 vindo de J3
        return TwoJarsState((j4 + amount, j3 - amount))
    elif move == 'pourJ4intoJ3':
        amount = min(j4, 3 - j3)   # quanto cabe em J3 vindo de J4
        return TwoJarsState((j4 - amount, j3 + amount))
```

### `__eq__`
```python
def __eq__(self, other):
    return self.jars == other.jars
```
Necessário para que o conjunto `explored` do algoritmo de busca reconheça estados iguais como já visitados.

---

## Solução encontrada pelo BFS (a partir do estado (0,0))

| Passo | Ação | J4 | J3 |
|---|---|---|---|
| 0 | — | 0 | 0 |
| 1 | fillJ4 | 4 | 0 |
| 2 | pourJ4intoJ3 | 1 | 3 |
| 3 | emptyJ3 | 1 | 0 |
| 4 | pourJ4intoJ3 | 0 | 1 |
| 5 | fillJ4 | 4 | 1 |
| 6 | pourJ4intoJ3 | **2** | 3 |

**Resultado:** J4 = 2 litros ✓ — em 6 operações (caminho ótimo encontrado pelo BFS).
