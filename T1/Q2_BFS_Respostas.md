# Q2 — Busca em Largura (BFS)

## Pergunta 1: A implementação do BFS encontra a solução ótima?

**Sim.** O BFS sempre encontra a solução ótima em grafos com custo uniforme (custo 1 por passo), que é exatamente o caso do labirinto do Pacman. Isso acontece porque o BFS explora os nós camada por camada — primeiro todos os estados a distância 1, depois a distância 2, e assim por diante. O **primeiro** caminho que chega ao objetivo é necessariamente o mais curto.

Isso contrasta diretamente com o DFS: enquanto o DFS encontrou um caminho de **130 passos** no `mediumMaze`, o BFS encontra o caminho **ótimo** para o mesmo labirinto.

## Pergunta 2: Quantas ações compõem a solução encontrada pelo BFS no quebra-cabeça de 8 peças?

A solução encontrada pelo BFS para o `eightpuzzle.py` depende do estado inicial gerado aleatoriamente. Em geral, o BFS encontra a **solução ótima** (menor número de movimentos possível) para qualquer configuração inicial, pois o problema tem custo uniforme. Um valor típico fica entre 20 e 26 movimentos para estados iniciais aleatórios.

O importante é que o código do BFS funcionou para o quebra-cabeça de 8 peças **sem nenhuma modificação**, porque a implementação é genérica — ela trabalha com qualquer `SearchProblem` que implemente a interface definida em `search.py`.

---

## Diferença fundamental em relação ao DFS

| Aspecto | DFS (Stack) | BFS (Queue) |
|---|---|---|
| Estrutura de dados | Pilha — LIFO | Fila — FIFO |
| Ordem de exploração | Mais profundo primeiro | Mais raso primeiro |
| Garante solução ótima? | Não | Sim (custo uniforme) |
| Uso de memória | Menor | Maior |

## Implementação

```python
def breadthFirstSearch(problem):
    node = {'STATE': problem.getStartState(), 'PATH-COST': 0}
    frontier = util.Queue()        # ← fila: FIFO, explora o mais raso primeiro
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
            if successor[0] not in explored:
                frontier.push(getChildNode(successor, node))
    return []
```

A única diferença estrutural em relação ao DFS é a troca de `util.Stack()` por `util.Queue()`. Todo o restante da lógica — estrutura do nó, conjunto de explorados, reconstrução do caminho — é idêntico.
