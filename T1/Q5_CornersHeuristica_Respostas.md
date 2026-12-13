# Q5 — Heurística para o Problema dos Cantos (cornersHeuristic)

## O que é uma heurística admissível e consistente?

**Admissível:** h(n) nunca superestima o custo real até o objetivo. Formalmente: `h(n) ≤ custo_real(n, objetivo)`.

**Consistente (ou monótona):** para cada nó n e cada sucessor n' gerado por uma ação de custo c, vale: `h(n) ≤ c + h(n')`. Isso garante que o valor f = g + h nunca diminui ao longo de qualquer caminho, o que é necessário para a corretude do A* em graph search.

A consistência implica admissibilidade. Heurísticas derivadas de **relaxamentos do problema** (ignorar algumas restrições) são geralmente consistentes.

---

## Heurística implementada: Cadeia Gulosa de Manhattan

A ideia é simular o custo mínimo para visitar todos os cantos restantes, usando distância de Manhattan como aproximação.

### Algoritmo:
1. Identifica os cantos ainda não visitados
2. A partir da posição atual, vai ao canto **mais próximo** (por Manhattan)
3. A partir desse canto, vai ao próximo mais próximo
4. Repete até visitar todos os cantos restantes
5. Retorna a soma das distâncias percorridas nessa cadeia

```python
def cornersHeuristic(state, problem):
    position, visited = state
    remaining = [c for c, v in zip(problem.corners, visited) if not v]

    if not remaining:
        return 0  # estado objetivo: heurística = 0

    total = 0
    current = position
    while remaining:
        distances = [abs(current[0]-c[0]) + abs(current[1]-c[1]) for c in remaining]
        closest_idx = distances.index(min(distances))
        total += distances[closest_idx]
        current = remaining.pop(closest_idx)

    return total
```

---

## Por que é admissível?

A distância de Manhattan entre dois pontos é sempre **≤ distância real no labirinto** (porque o labirinto tem paredes que podem aumentar o caminho). Portanto, a soma das distâncias de Manhattan na cadeia é sempre um limite inferior do custo real — nunca superestima.

## Por que é consistente?

Ao dar um passo de custo 1, a heurística pode cair no máximo 1 unidade (porque a distância de Manhattan ao próximo canto diminui no máximo 1 por passo). Isso satisfaz `h(n) ≤ 1 + h(n')`, que é a condição de consistência.

## Por que não é trivial?

Retorna 0 apenas no estado objetivo (todos os cantos visitados). Para qualquer outro estado, retorna um valor positivo que reflete o trabalho restante — diferente da heurística trivial que retorna 0 em todos os lugares.

---

## Verificação de consistência

Pode-se verificar computacionalmente: se A* e UCS (A* com h=0) retornam caminhos de **mesmo comprimento**, a heurística é consistente. Além disso, ao expandir cada nó, o valor f dos filhos deve ser ≥ f do pai.
