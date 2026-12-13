# Q6 — Comendo Todas as Pílulas (foodHeuristic)

## O Problema

O `FoodSearchProblem` é significativamente mais difícil que o `CornersProblem`. O estado agora é `(posição_pacman, foodGrid)`, onde `foodGrid` é uma grade que indica onde ainda há comida. O espaço de estados é exponencial no número de pílulas.

Mesmo o UCS (A* com h=0) leva cerca de 13 segundos e explora ~16.000 nós no `trickySearch`. Uma boa heurística reduz drasticamente esse número.

---

## Heurística implementada

A heurística combina duas informações:

1. **Distância até a comida mais próxima** — o mínimo que o Pacman precisa andar antes de começar a comer
2. **Maior distância entre quaisquer dois itens de comida** — captura o "diâmetro" do conjunto de comida, ou seja, a extensão mínima do caminho que ainda precisa ser percorrida para cobrir toda a comida

```python
def foodHeuristic(state, problem):
    position, foodGrid = state

    def getMazeDistance(start, end):
        try:
            return problem.heuristicInfo[(start, end)]
        except:
            dist = mazeDistance(start, end, problem.startingGameState)
            problem.heuristicInfo[(start, end)] = dist
            return dist

    distances = []
    distances_food = [0]
    for food in foodGrid.asList():
        distances.append(getMazeDistance(position, food))
        for tofood in foodGrid.asList():
            distances_food.append(getMazeDistance(food, tofood))

    return min(distances) + max(distances_food) if len(distances) else max(distances_food)
```

### O que cada parte captura:

- `min(distances)` = distância real (no labirinto) até a comida mais próxima. Essa parte é admissível sozinha porque o Pacman precisa andar pelo menos essa distância.
- `max(distances_food)` = maior distância entre dois itens de comida. Isso estima o "comprimento mínimo" necessário para cobrir todos os extremos do conjunto de comida restante.

### Cache com `heuristicInfo`

`mazeDistance` é calculada via BFS — uma operação cara. O dicionário `problem.heuristicInfo` armazena pares `(ponto_a, ponto_b) → distância` para evitar recalcular a mesma distância múltiplas vezes durante a busca.

---

## Por que é admissível e consistente?

`mazeDistance` retorna a distância **real** no labirinto (via BFS), que é sempre ≤ custo real do caminho ótimo. Portanto a heurística nunca superestima. A distância real satisfaz a desigualdade triangular, garantindo consistência.

## Retorna 0 no estado objetivo?

Sim: quando `foodGrid.asList()` está vazio (sem comida), `distances` está vazio e `distances_food = [0]`, então a heurística retorna `max([0]) = 0`. ✓

---

## Resultado esperado

Com essa heurística, o A* expande muito menos nós do que o UCS no `trickySearch`, ficando dentro das faixas de pontuação do autograder.
