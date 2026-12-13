# Q7 — Busca Subótima (ClosestDotSearchAgent)

## O que foi implementado

### `AnyFoodSearchProblem.isGoalState`

O objetivo é qualquer posição que contenha comida:

```python
def isGoalState(self, state):
    x, y = state
    return self.food[x][y]
```

### `findPathToClosestDot`

Resolve o `AnyFoodSearchProblem` usando BFS — que garante o caminho mais curto até **alguma** comida:

```python
def findPathToClosestDot(self, gameState):
    problem = AnyFoodSearchProblem(gameState)
    return search.breadthFirstSearch(problem)
```

O `ClosestDotSearchAgent` chama `findPathToClosestDot` repetidamente: come a comida mais próxima, atualiza o estado, e repete até limpar o tabuleiro.

---

## Pergunta: Por que o ClosestDotSearchAgent não é ótimo globalmente?

O agente é **localmente ótimo** (sempre vai à comida mais próxima), mas **globalmente subótimo**. A estratégia gulosa não considera o custo total do plano completo.

### Exemplo concreto onde a estratégia gulosa falha:

```
Imagine o seguinte labirinto simplificado (P = Pacman, pontos = comida):

. . . . . P . A . . . . .
              |
              B
```

- A comida **B** está logo abaixo do Pacman (distância 1)
- A comida **A** está à direita do Pacman (distância 2)
- Existe uma longa sequência de comida à esquerda (distância grande)

**Estratégia gulosa:** vai a B (mais próxima), sobe de volta, vai a A, depois percorre toda a sequência à esquerda.

**Estratégia ótima:** vai à esquerda primeiro (percorrendo a longa sequência), depois pega A e B no retorno — sem precisar voltar para o meio.

O problema é que ir à comida mais próxima agora pode nos afastar de regiões com muita comida agrupada, exigindo idas e vindas custosas depois.

### Diagrama do exemplo:

```
 Comida: [F1] [F2]       [P]    [F3]
 ----------------------------------------
 F1, F2 estão à esquerda (longe)
 F3 está à direita (perto)

 Guloso:  P → F3 → P → F2 → F1   (custo alto por voltar)
 Ótimo:   P → F2 → F1 → voltar → F3 (ou P → F3 → F2 → F1, dependendo das distâncias)
```

A estratégia gulosa "se arrepende" de não ter planejado a rota completa desde o início.

---

## Custo no bigSearch

O agente resolve o `bigSearch` com custo de caminho **350** em menos de 1 segundo. Isso é subótimo (o caminho ótimo seria mais curto), mas é uma solução rápida e razoável — útil quando o planejamento ótimo seria computacionalmente inviável.
