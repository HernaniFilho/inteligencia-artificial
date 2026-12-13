# Q1 — Busca em Profundidade (DFS)

## Pergunta 1: A ordem de exploração foi de acordo com o esperado?

Sim. O DFS explora sempre o nó mais profundo da fronteira primeiro, porque usa uma **pilha (Stack)**. O comportamento esperado é que o algoritmo "mergulhe" por um caminho até não poder mais avançar, e só então volte (backtrack) para explorar outros ramos. Nos testes com `tinyMaze`, `mediumMaze` e `bigMaze`, os estados são coloridos de vermelho mais intenso quanto mais cedo foram explorados — e esse padrão confirma que o DFS explora em profundidade antes de explorar em largura, exatamente como esperado.

## Pergunta 2: O Pacman realmente passa por todos os estados explorados no seu caminho para o objetivo?

**Não.** O DFS pode explorar muitos estados que não fazem parte do caminho final. Ele expande ramos inteiros que se revelam becos sem saída antes de encontrar o caminho correto. O caminho executado pelo Pacman (a sequência de ações retornada) é apenas o trajeto do nó inicial até o nó objetivo — mas a busca explorou muito mais estados ao longo do processo. Os estados coloridos no labirinto mostram todos os explorados; o caminho percorrido é apenas um subconjunto deles.

## Pergunta 3: A solução do DFS para o mediumMaze (comprimento 130) é ótima?

**Não, a solução não é ótima.** O DFS não garante encontrar o caminho mais curto. Ele encontra *algum* caminho até o objetivo, mas esse caminho pode ser muito mais longo do que o necessário.

O que o DFS está fazendo de "errado" do ponto de vista de otimalidade: ele segue o primeiro caminho fundo que encontra, sem considerar se existem caminhos mais curtos. A Stack faz com que ele explore um único ramo completamente antes de considerar alternativas. Assim, pode chegar ao objetivo por uma rota longa e tortuosa, enquanto uma rota muito mais curta existia por outro ramo que ainda não havia sido explorado.

Para encontrar a solução ótima em grafos com custo uniforme, é necessário usar BFS (Q2) ou A* (Q3).

---

## Implementação

```python
def depthFirstSearch(problem):
    node = {'STATE': problem.getStartState(), 'PATH-COST': 0}
    frontier = util.Stack()        # ← pilha: LIFO, explora o mais profundo primeiro
    frontier.push(node)
    closed = set()

    while not frontier.isEmpty():
        node = frontier.pop()
        if node['STATE'] in closed:
            continue
        closed.add(node['STATE'])
        if problem.isGoalState(node['STATE']):
            return getActionSequence(node)
        for successor in problem.expand(node['STATE']):
            frontier.push(getChildNode(successor, node))
    return []
```

**Estrutura do nó:** cada nó guarda `STATE`, `ACTION`, `PARENT` e `PATH-COST`. Ao chegar no objetivo, a função `getActionSequence` sobe pela cadeia de pais para reconstruir o caminho.
