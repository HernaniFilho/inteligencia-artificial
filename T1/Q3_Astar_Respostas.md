# Q3 — Busca A*

## Pergunta: O que acontece em openMaze para as várias estratégias de busca?

O `openMaze` é um labirinto com poucas paredes e muitos caminhos possíveis — o que torna a diferença entre os algoritmos muito evidente:

- **DFS:** Explora de forma errática, mergulhando em caminhos longos e desnecessários. Pode encontrar uma solução muito distante da ótima, e explora uma quantidade enorme de estados no processo. O comportamento é especialmente ruim em espaços abertos, onde há muitas opções a cada passo.

- **BFS:** Encontra a solução ótima, mas expande *muitos* nós — porque precisa explorar todas as direções uniformemente, camada por camada. Em um labirinto aberto, isso significa explorar uma "bolha" circular gigante de estados antes de chegar ao objetivo.

- **UCS (A* com heurística nula):** Comportamento idêntico ao BFS quando todos os custos são iguais. Também expande muitos nós sem direção.

- **A* com heurística de Manhattan:** Expande significativamente menos nós do que os outros. A heurística guia a busca na direção do objetivo, evitando explorar estados que estão "longe" do caminho certo. No `bigMaze`, o A* expande 549 nós contra 620 do UCS — e essa diferença fica ainda mais dramática em espaços abertos como o `openMaze`.

**Conclusão:** Em espaços abertos (openMaze), o A* com uma boa heurística tem vantagem ainda maior sobre os outros algoritmos, pois a heurística direciona a busca eficientemente enquanto DFS e BFS desperdiçam tempo explorando direções irrelevantes.

---

## Como funciona o A*

A* usa uma **fila de prioridade** onde a prioridade de cada nó é:

```
f(n) = g(n) + h(n)
```

- `g(n)` = custo real do caminho percorrido até o nó n
- `h(n)` = estimativa heurística do custo de n até o objetivo

O nó com menor `f(n)` é sempre expandido primeiro. Isso garante que o algoritmo equilibre o custo já gasto e a estimativa do que ainda falta.

## Implementação

```python
def aStarSearch(problem, heuristic=nullHeuristic):
    node = {'STATE': problem.getStartState(), 'PATH-COST': 0}
    fn = lambda n: n['PATH-COST'] + heuristic(n['STATE'], problem=problem)
    frontier = util.PriorityQueueWithFunction(fn)
    frontier.push(node)
    explored = set()

    while not frontier.isEmpty():
        node = frontier.pop()
        if node['STATE'] in explored:
            continue
        explored.add(node['STATE'])
        if problem.isGoalState(node['STATE']):
            return getActionSequence(node)
        for successor in problem.expand(node['STATE']):
            frontier.push(getChildNode(successor, node))
    return []
```

## Por que a heurística de Manhattan é admissível?

A distância de Manhattan calcula `|x1 - x2| + |y1 - y2|` — a distância mínima se não houvesse paredes. Como o labirinto tem paredes que só aumentam o caminho real, Manhattan **nunca superestima** o custo real. Portanto é admissível, e como deriva de um relaxamento do problema, também é consistente.
