# Roteiro para o Vídeo — GCC1734 Trabalho 1

> **Dica:** Grave a tela enquanto executa os comandos. Fale de forma calma e clara. Mostre o código antes de executar.

---

## Abertura (~ 1 min)

"Olá! Neste vídeo apresento o Trabalho 1 da disciplina GCC1734 — Inteligência Artificial. O trabalho consiste na implementação de algoritmos de busca aplicados ao mundo do Pacman, além de um problema de busca extra com jarros de água. Vou apresentar cada questão, mostrar o código implementado, executar os testes e responder as perguntas do enunciado."

---

## Q1 — DFS (~ 3–4 min)

**[Mostre o código do `depthFirstSearch` em `search.py`]**

"Na Q1 implementei o algoritmo de Busca em Profundidade. A estrutura central é a pilha — uso `util.Stack()`. Cada nó guarda o estado, a ação que gerou ele, o nó pai e o custo acumulado. Quando chego ao objetivo, subo pela cadeia de pais para reconstruir o caminho."

**[Execute:]**
```
python pacman.py -l tinyMaze -p SearchAgent
python pacman.py -l mediumMaze -p SearchAgent
python pacman.py -l bigMaze -z .5 -p SearchAgent
```

**[Responda as perguntas enquanto observa a execução:]**

"Primeira pergunta do enunciado: *a ordem de exploração foi de acordo com o esperado?* Sim. O DFS vai fundo antes de voltar — os estados mais vermelhos são os explorados primeiro, e vemos que ele segue um ramo completamente antes de explorar outros."

"Segunda pergunta: *o Pacman passa por todos os estados explorados no caminho?* Não. O DFS explora muitos estados que são becos sem saída. O caminho final é apenas um subconjunto dos estados visitados."

"Terceira pergunta: *a solução de 130 passos no mediumMaze é ótima?* Não. O DFS não garante solução ótima — ele encontra o primeiro caminho possível até o objetivo, que pode ser muito mais longo que o necessário. A pilha faz o algoritmo ir fundo por um ramo antes de considerar alternativas mais curtas."

**[Execute o autograder:]**
```
python autograder.py -q q1
```

---

## Q2 — BFS (~ 3–4 min)

**[Mostre o código do `breadthFirstSearch` em `search.py`]**

"Na Q2 implementei o BFS. A única mudança estrutural em relação ao DFS é trocar `util.Stack()` por `util.Queue()`. Com a fila FIFO, o algoritmo explora todos os estados de distância 1 antes dos de distância 2, e assim por diante — garantindo a solução ótima."

**[Execute:]**
```
python pacman.py -l mediumMaze -p SearchAgent -a fn=bfs
python pacman.py -l bigMaze -p SearchAgent -a fn=bfs -z .5
python eightpuzzle.py
```

**[Responda:]**

"Pergunta do enunciado: *a implementação encontra a solução ótima?* Sim — o BFS sempre encontra o caminho mais curto em grafos com custo uniforme, que é o caso aqui."

"Outra pergunta: *quantas ações na solução do quebra-cabeça de 8 peças?* [Diga o número que aparecer na execução]. O código funciona sem nenhuma modificação para o quebra-cabeça porque a implementação é genérica — trabalha com qualquer `SearchProblem`."

**[Execute:]**
```
python autograder.py -q q2
```

---

## Q3 — A* (~ 3–4 min)

**[Mostre o código do `aStarSearch` em `search.py`]**

"Na Q3 implementei o A*. Ele usa uma fila de prioridade onde a prioridade é f(n) = g(n) + h(n): o custo real já gasto mais a estimativa heurística. Uso `util.PriorityQueueWithFunction` com uma lambda que calcula esse f."

**[Execute:]**
```
python pacman.py -l bigMaze -z .5 -p SearchAgent -a fn=astar,heuristic=manhattanHeuristic
```

**[Responda:]**

"Pergunta do enunciado: *o que acontece no openMaze para as várias estratégias?* O openMaze tem poucas paredes. O DFS se perde explorando caminhos longos desnecessários. O BFS expande uma bolha enorme de estados em todas as direções. Já o A* com Manhattan se destaca: a heurística aponta para o objetivo, expandindo muito menos nós. A diferença que é de 549 vs 620 no bigMaze se torna muito maior num espaço aberto como o openMaze."

"A heurística de Manhattan é admissível porque ignora as paredes — a distância real só pode ser igual ou maior, nunca menor. Portanto nunca superestima."

**[Execute:]**
```
python autograder.py -q q3
```

---

## Q4 — CornersProblem (~ 4–5 min)

**[Mostre o código da classe `CornersProblem` em `searchAgents.py`]**

"Na Q4 implementei o problema de encontrar todos os cantos. O desafio é representar o estado de forma que o algoritmo saiba quais cantos já foram visitados."

"A representação escolhida é uma tupla: posição do Pacman mais uma tupla de 4 booleanos — um para cada canto. Por exemplo: `((3,2), (True, False, False, True))` significa que o Pacman está em (3,2) e visitou o primeiro e o quarto cantos."

"No `getNextState`, a cada movimento verifico se a nova posição é um canto não visitado, e atualizo a tupla de booleanos."

"O objetivo é quando todos os 4 booleanos são True: `return all(state[1])`."

**[Execute:]**
```
python pacman.py -l tinyCorners -p SearchAgent -a fn=bfs,prob=CornersProblem
python pacman.py -l mediumCorners -p SearchAgent -a fn=bfs,prob=CornersProblem
```

"Importante: o enunciado alerta para não usar GameState como estado de busca — isso tornaria o espaço de estados enorme. A representação minimal mantém o problema gerenciável: apenas `largura × altura × 16` estados possíveis."

**[Execute:]**
```
python autograder.py -q q4
```

---

## Q5 — Heurística dos Cantos (~ 3–4 min)

**[Mostre o código da `cornersHeuristic` em `searchAgents.py`]**

"Na Q5 implementei uma heurística consistente para o CornersProblem. A ideia é uma cadeia gulosa de distâncias de Manhattan: a partir da posição atual, vou ao canto não visitado mais próximo, depois ao próximo mais próximo a partir daí, e somo essas distâncias."

"Por que é admissível: a distância de Manhattan nunca supera a distância real no labirinto — paredes só aumentam o caminho. Portanto a heurística é sempre um limite inferior do custo real."

"Por que é consistente: ao dar um passo de custo 1, a heurística cai no máximo 1 — satisfazendo `h(n) ≤ 1 + h(n')`."

"Ela retorna 0 no estado objetivo, quando não há cantos restantes."

**[Execute:]**
```
python pacman.py -l mediumCorners -p AStarCornersAgent -z 0.5
python autograder.py -q q5
```

---

## Q6 — Heurística para Toda a Comida (~ 4–5 min)

**[Mostre o código da `foodHeuristic` em `searchAgents.py`]**

"Na Q6 a heurística para o `FoodSearchProblem` combina duas informações: a distância real até a comida mais próxima, e a maior distância entre quaisquer dois itens de comida restantes. Essa segunda parte captura o 'diâmetro' do problema — o quanto ainda precisa ser coberto."

"Uso `mazeDistance`, que calcula a distância real no labirinto via BFS. Para evitar recalcular, guardo os resultados em `problem.heuristicInfo`."

"A heurística retorna 0 quando não há comida restante, e nunca retorna valor negativo."

**[Execute:]**
```
python pacman.py -l testSearch -p AStarFoodSearchAgent
python pacman.py -l trickySearch -p AStarFoodSearchAgent
python autograder.py -q q6
```

---

## Q7 — Busca Subótima (~ 3–4 min)

**[Mostre o código de `isGoalState` e `findPathToClosestDot` em `searchAgents.py`]**

"Na Q7 implementei o agente guloso que sempre vai à comida mais próxima. Primeiro completei o `AnyFoodSearchProblem`: o objetivo é qualquer posição com comida — `return self.food[x][y]`. Depois implementei `findPathToClosestDot`: simplesmente aplico BFS nesse problema, que garante o caminho mais curto até alguma comida."

**[Execute:]**
```
python pacman.py -l bigSearch -p ClosestDotSearchAgent -z .5
```

"Pergunta do enunciado: *por que o agente não é ótimo globalmente?* Porque a estratégia gulosa é localmente ótima, mas pode tomar decisões que aumentam o custo total."

**[Mostre o diagrama ou desenhe na tela:]**

"Exemplo: imagine o Pacman no centro, com uma comida próxima à direita e uma longa sequência de comida à esquerda. O agente guloso vai à da direita primeiro. Depois precisa atravessar todo o tabuleiro para a esquerda. Se tivesse ido à esquerda primeiro, percorrendo a sequência toda, e pego a da direita no retorno, o custo total seria menor. A estratégia gulosa 'se arrepende' de não ter planejado o trajeto completo."

**[Execute:]**
```
python autograder.py -q q7
```

---

## Q8 — Problema dos Dois Jarros (~ 4–5 min)

**[Mostre o código da `TwoJarsState` em `twojars.py`]**

"Na Q8 modelei o problema clássico dos dois jarros como um problema de busca. Dado um jarro de 4 litros e um de 3 litros, como obter 2 litros no J4?"

"O estado é representado por um dicionário com os volumes atuais. O objetivo é `J4 == 2`."

"As ações possíveis são 6: encher cada jarro, esvaziar cada jarro, e transferir de um para o outro. O método `legalMoves` verifica as precondições — por exemplo, só posso encher J3 se ele não está cheio."

"O método `result` retorna um **novo** estado sem modificar o atual. Para as transferências, uso `min` para calcular o volume máximo que pode ser transferido sem ultrapassar a capacidade."

"O `__eq__` compara os dicionários de volumes — necessário para que o algoritmo de busca reconheça estados já visitados."

**[Execute:]**
```
python twojars.py
```

"O BFS encontra a solução ótima: encher J4, despejar em J3, esvaziar J3, despejar J4 em J3, encher J4, despejar em J3 — resultando em exatamente 2 litros em J4 em 6 operações."

---

## Encerramento (~ 30 s)

"Isso conclui a apresentação do Trabalho 1. Todos os algoritmos foram implementados e testados com o autograder. Obrigado!"

---

## Minutagem sugerida

| Item | Início sugerido |
|---|---|
| Abertura | 0:00 |
| Q1 — DFS | 0:45 |
| Q2 — BFS | 4:30 |
| Q3 — A* | 8:00 |
| Q4 — CornersProblem | 11:30 |
| Q5 — Heurística Cantos | 16:00 |
| Q6 — foodHeuristic | 19:30 |
| Q7 — Busca Subótima | 24:00 |
| Q8 — TwoJars | 27:30 |
| Encerramento | 32:30 |
