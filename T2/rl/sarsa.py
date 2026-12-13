"""
Item 2.4 — Agente SARSA (on-policy), derivado de QLearningAgentTabular.

Diferença central em relação ao Q-learning (off-policy):
  Q-learning: Q(s,a) ← Q(s,a) + α [r + γ max_a' Q(s',a') − Q(s,a)]
  SARSA:      Q(s,a) ← Q(s,a) + α [r + γ Q(s', a')           − Q(s,a)]
              onde a' é a ação *escolhida* pela política ε-greedy, não o máximo.

Isso faz o SARSA aprender o valor da política executada (incluindo exploração),
tornando-o mais conservador em ambientes com penalidades (ex: Cliff Walking).
"""

import numpy as np
from rl.qlt import QLearningAgentTabular
from rl.environment import Environment


class SARSAAgent(QLearningAgentTabular):
    """
    Agente SARSA (on-policy).
    Herda toda a estrutura de QLearningAgentTabular e sobrescreve apenas
    o método `update` e o loop de episódio.
    """

    def __init__(self, env: Environment, learning_rate: float, gamma: float,
                 epsilon_decay_rate: float, min_epsilon: float = 0.01,
                 max_epsilon: float = 1.0, verbose: bool = True):
        super().__init__(env, learning_rate, gamma, epsilon_decay_rate,
                         min_epsilon, max_epsilon, verbose)
        if self.verbose:
            print("Modo: SARSA (on-policy)")

    # ------------------------------------------------------------------
    # Regra de atualização SARSA
    # ------------------------------------------------------------------
    def update(self, state: int, action: int, reward: float,
               next_state: int, next_action: int) -> None:
        """
        Q(s,a) ← Q(s,a) + α [r + γ Q(s', a') − Q(s,a)]
        Usa Q(s', a') — valor da ação *escolhida*, não o máximo.
        """
        next_q = self.q_table[next_state, next_action]
        td_target = reward + self.gamma * next_q
        td_error  = td_target - self.q_table[state, action]
        self.q_table[state, action] += self.learning_rate * td_error

    # ------------------------------------------------------------------
    # Loop de episódio (SARSA precisa escolher a' antes de atualizar)
    # ------------------------------------------------------------------
    def _run_episode(self, episode: int):
        state, _ = self.env.reset()
        state = self.env.get_state_id(state)

        action = self.choose_action(state)          # a₀ escolhida
        total_reward, penalties, steps = 0.0, 0, 0

        while True:
            next_obs, reward, terminated, truncated, _ = self.env.step(action)
            next_state  = self.env.get_state_id(next_obs)
            next_action = self.choose_action(next_state)   # a' escolhida (on-policy)

            self.update(state, action, reward, next_state, next_action)

            total_reward += reward
            if reward < 0:
                penalties += 1
            steps += 1

            state  = next_state
            action = next_action

            if terminated or truncated:
                self._epsilon_decay(episode)
                break

        return total_reward, penalties, steps
