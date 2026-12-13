import numpy as np

from rl.environment import Environment

N_BINS = 20  # bins por variável → 20×20 = 400 estados discretos


class MountainCarEnvironment(Environment):
    """
    Adapta MountainCar-v0 (espaço contínuo) para Q-learning tabular
    via discretização por bins uniformes (item 2.2).

    Estado contínuo: (position, velocity)
      position ∈ [-1.2,  0.6]
      velocity ∈ [-0.07, 0.07]

    Cada variável é dividida em N_BINS intervalos.
    Estado discreto = idx_pos * N_BINS + idx_vel
    """

    def __init__(self, env):
        super().__init__(env)
        low = env.observation_space.low
        high = env.observation_space.high
        self.bins = [np.linspace(low[i], high[i], N_BINS + 1)[1:-1] for i in range(2)]

    def get_num_states(self):
        return N_BINS * N_BINS

    def get_num_actions(self):
        return self.env.action_space.n  # 3

    def get_state_id(self, obs):
        idx_pos = int(np.digitize(obs[0], self.bins[0]))
        idx_vel = int(np.digitize(obs[1], self.bins[1]))
        idx_pos = min(idx_pos, N_BINS - 1)
        idx_vel = min(idx_vel, N_BINS - 1)
        return idx_pos * N_BINS + idx_vel

    def get_random_action(self):
        return self.env.action_space.sample()
