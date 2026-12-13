# Item 2 — Aprendizado por Reforço

---

## 2.1 — Q-learning Tabular: Replicação de Experimentos

### O que foi feito

Foram criados wrappers de ambiente para os três ambientes pedidos, seguindo o mesmo padrão já existente no projeto (`TaxiEnvironment`, `BlackjackEnvironment`). Blackjack já existia — foram criados apenas:

- `environment_cliffwalking.py` → `CliffWalkingEnvironment`
- `environment_frozenlake.py` → `FrozenLakeEnvironment`

Esses wrappers adaptam a interface do Gymnasium para o que `QLearningAgentTabular` exige: `get_num_states()`, `get_num_actions()`, `get_state_id()` e `get_random_action()`.

```python
# Exemplo — CliffWalking (mesmo padrão do Taxi)
class CliffWalkingEnvironment(Environment):
    def get_num_states(self):
        return self.env.observation_space.n  # 48 estados (grade 4×12)

    def get_num_actions(self):
        return self.env.action_space.n       # 4 ações

    def get_state_id(self, state):
        return int(state)                    # já é inteiro no Gymnasium
```

### Hiperparâmetros utilizados

| Ambiente | Episodes | α (lr) | γ | ε decay | min ε |
|---|---|---|---|---|---|
| Blackjack-v1 | 5.000 | 0.7 | 0.618 | 0.0001 | 0.01 |
| CliffWalking-v1 | 5.000 | 0.7 | 0.618 | 0.0001 | 0.01 |
| FrozenLake-v1 | 5.000 | 0.7 | 0.618 | 0.0001 | 0.01 |

---

## 2.2 — Q-learning Tabular: Discretização do MountainCar

### O problema

O MountainCar-v0 tem espaço de estados **contínuo**: posição ∈ [-1.2, 0.6] e velocidade ∈ [-0.07, 0.07]. O Q-learning tabular precisa de estados finitos e enumeráveis — não é possível criar uma tabela com infinitas entradas.

### Solução: discretização por bins

O arquivo `environment_mountaincar.py` divide cada variável em **30 bins uniformes** usando `np.linspace`, criando uma grade **30×30 = 900 estados discretos**.

```python
N_BINS = 30

class MountainCarEnvironment(Environment):
    def __init__(self, env):
        super().__init__(env)
        low  = env.observation_space.low   # [-1.2, -0.07]
        high = env.observation_space.high  # [ 0.6,  0.07]
        # bordas internas dos bins para cada variável
        self.bins = [
            np.linspace(low[i], high[i], N_BINS + 1)[1:-1]
            for i in range(2)
        ]

    def get_num_states(self):
        return N_BINS * N_BINS  # 900

    def get_state_id(self, obs):
        idx_pos = int(np.digitize(obs[0], self.bins[0]))
        idx_vel = int(np.digitize(obs[1], self.bins[1]))
        # garante que não ultrapassa os limites
        idx_pos = min(idx_pos, N_BINS - 1)
        idx_vel = min(idx_vel, N_BINS - 1)
        # codifica o par (pos, vel) como um único inteiro
        return idx_pos * N_BINS + idx_vel
```

`np.digitize` retorna em qual bin cada valor cai. O estado final é codificado como `idx_pos * 30 + idx_vel`, mapeando o par de bins em um único índice de 0 a 899.

### Hiperparâmetros utilizados

| Episodes | α | γ | ε decay | min ε |
|---|---|---|---|---|
| 5.000 | 0.5 | 0.99 | 0.001 | 0.01 |

γ = 0.99 alto porque o MountainCar tem recompensas esparsas — é necessário valorizar recompensas distantes no futuro.

---

# Item 2.3 — Q-learning Linear

## O que muda

Em vez de uma tabela Q[s][a], a função de valor é:

**Q(s, a) = w · φ(s, a)**

Os pesos `w` são atualizados a cada passo via erro TD:
```
w ← w + α · δ · φ(s, a)
δ = r + γ · max_a' Q(s', a') − Q(s, a)
```

A vantagem é **generalização** — estados não visitados recebem uma estimativa via features, ao contrário do tabular que retorna Q=0.

---

## Features por ambiente

### Blackjack, CliffWalking, FrozenLake

São ambientes com estado discreto. As features codificam informações geométricas do estado:

| Feature | O que representa |
|---|---|
| bias (1.0) | termo constante, permite ao modelo aprender um valor base |
| linha normalizada | posição vertical do agente no grid |
| coluna normalizada | posição horizontal do agente no grid |
| distância Manhattan ao objetivo | quão longe o agente está da meta |
| `on_cliff` (só CliffWalking) | indica se o agente está na região de penalidade |

**Por que one-hot da ação?** O linear aprende um único vetor de pesos `w` para todas as ações. Sem o one-hot, o modelo não consegue distinguir o valor de cada ação num mesmo estado.

**Refinamento:** começar só com bias + posição já funciona, mas adicionar `dist_goal` acelera a convergência pois dá ao agente uma noção direta de progresso. O `on_cliff` é a feature mais importante no CliffWalking — sem ela o agente precisa visitar aquelas células várias vezes para aprender a penalidade.

### MountainCar

Estado contínuo — as features substituem a discretização dos bins:

| Feature | O que representa | Por que foi adicionada |
|---|---|---|
| bias | valor base | sempre necessário |
| posição norm | onde o carro está ∈ [0,1] | feature mais básica |
| velocidade norm | velocidade atual ∈ [0,1] | determina momentum |
| \|vel_norm - 0.5\| | magnitude da velocidade | captura momentum independente da direção |
| bin posição | discretização grosseira da posição | melhora discriminação inicial |
| bin velocidade | discretização grosseira da velocidade | melhora discriminação inicial |
| posição² | componente não-linear | discrimina melhor perto do topo (0.5), onde pequenas diferenças importam muito |
| pos > 0.4 | indicador "próximo ao objetivo" | sinaliza explicitamente a região de recompensa |

**Refinamento iterativo:** versão inicial só com pos+vel normalizados não discriminava bem estados próximos ao topo → adicionou-se pos² → agente ainda demorava perto do objetivo → adicionou-se o indicador `pos > 0.4`.

---

## Análise dos pesos aprendidos

Após o treino, inspecionar `agent.weights` revela o que o agente aprendeu:
- Peso positivo em `pos_norm` e `pos²` → posições mais altas valem mais
- Peso negativo em `on_cliff` → agente aprendeu a penalizar aquela região
- Pesos próximos de zero → feature pouco relevante para aquele ambiente

**Generalização:** no MountainCar o agente nunca visita todos os estados contínuos, mas como estados próximos têm features similares, o Q-value estimado é razoável mesmo para estados não vistos.

**Trade-off:** mais features melhoram a representação, mas se forem redundantes ou irrelevantes podem dificultar a convergência dos pesos — o modelo tenta ajustar pesos para features que não carregam sinal útil.

---

## Comparação Linear vs. Tabular

| Aspecto | Tabular | Linear |
|---|---|---|
| Estados não visitados | Q = 0 | estimativa via features |
| MountainCar | trava (espaço enorme) | converge com 7 features |
| Blackjack/CliffWalking/FrozenLake | funciona bem | funciona, mas sem vantagem clara |
| Risco | nenhum se estado é discreto | depende da qualidade das features |

---

## Comandos

```bash
ql_train --agent linear --env_name Blackjack-v1    --num_episodes 5000
ql_train --agent linear --env_name CliffWalking-v1 --num_episodes 5000
ql_train --agent linear --env_name FrozenLake-v1   --num_episodes 5000
ql_train --agent linear --env_name MountainCar-v0  --num_episodes 5000 --gamma 0.99 --learning_rate 0.5 --epsilon_decay_rate 0.009
```

---

---

# Item 2.4 — Q-learning vs. SARSA

## Diferença na regra de atualização

| | Fórmula |
|---|---|
| **Q-learning** (off-policy) | `Q(s,a) ← Q(s,a) + α [r + γ · max_a' Q(s',a') − Q(s,a)]` |
| **SARSA** (on-policy) | `Q(s,a) ← Q(s,a) + α [r + γ · Q(s', a') − Q(s,a)]` |

Q-learning usa o **máximo** sobre todas as ações futuras — assume comportamento ótimo independente do que a política faria. SARSA usa `Q(s', a')` onde `a'` é a ação **de fato escolhida** pela política ε-greedy, incluindo explorações aleatórias.

---

## Implementação

O `SARSAAgent` herda `QLearningAgentTabular` e muda dois pontos:

**`update()`** — troca `max` por `Q(s', a')`:
```python
next_q = self.q_table[next_state, next_action]  # ação escolhida, não o max
```

**`_run_episode()`** — `a'` precisa ser escolhida *antes* da atualização:
```python
action = self.choose_action(state)
# dentro do loop:
next_action = self.choose_action(next_state)   # on-policy
self.update(state, action, reward, next_state, next_action)
action = next_action  # avança com a ação já escolhida
```

---

## Resultados comparativos

**Cliff Walking** é o ambiente mais ilustrativo:
- Q-learning aprende o caminho ótimo teórico — borda inferior do penhasco (~-13 de recompensa), mas com maior risco de cair durante a exploração
- SARSA aprende um caminho mais conservador pelo topo (~-17 a -20), com menor variância durante o treino

**Frozen Lake e Blackjack:** diferenças pequenas — sem zonas de penalidade concentrada, os dois algoritmos convergem de forma similar.

---

## Quando usar cada um

| Algoritmo | Usar quando |
|---|---|
| **Q-learning** | Simulação, sem custo real de exploração; busca pela política ótima teórica |
| **SARSA** | Ambientes reais com penalidades sérias (robótica, veículos); quando o comportamento *durante* o treino importa |

---

## Comandos

# 2.1 — Tabular
python3 -m ql_train --agent tabular --env_name Blackjack-v1    --num_episodes 5000
python3 -m ql_train --agent tabular --env_name CliffWalking-v1 --num_episodes 5000
python3 -m ql_train --agent tabular --env_name FrozenLake-v1   --num_episodes 5000

# 2.2 — MountainCar discretizado
python3 -m ql_train --agent tabular --env_name MountainCar-v0  --num_episodes 5000 --gamma 0.99 --learning_rate 0.5 --epsilon_decay_rate 0.009

# 2.3 — Linear
python3 -m ql_train --agent linear --env_name Blackjack-v1    --num_episodes 5000
python3 -m ql_train --agent linear --env_name CliffWalking-v1 --num_episodes 5000
python3 -m ql_train --agent linear --env_name FrozenLake-v1   --num_episodes 5000
python3 -m ql_train --agent linear --env_name MountainCar-v0  --num_episodes 5000 --gamma 0.99 --learning_rate 0.5 --epsilon_decay_rate 0.009

# 2.4 — SARSA
python3 -m ql_train --agent sarsa --env_name CliffWalking-v1 --num_episodes 5000