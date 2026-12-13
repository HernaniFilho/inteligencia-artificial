import numpy as np
from rl.qll_feature_extractor import FeatureExtractor


N_BINS = 10  # bins para discretização nas features lineares


class MountainCarFeatureExtractor(FeatureExtractor):
    """
    Features para MountainCar-v0 (item 2.3).

    f0 = bias
    f1 = posição normalizada ∈ [0,1]
    f2 = velocidade normalizada ∈ [0,1]
    f3 = magnitude da velocidade (|vel_norm - 0.5|)
    f4 = bin de posição / N_BINS  (discretização grosseira)
    f5 = bin de velocidade / N_BINS
    f6 = posição² (componente não-linear para melhor discriminação)
    f7 = indicador "próximo ao objetivo" (pos > 0.4)
    + one-hot da ação (3 valores)

    Refinamento em relação a features simples:
    - f6 (quadrático) melhora discriminação próximo ao pico
    - f7 sinaliza explicitamente a região de recompensa
    - f3 captura momentum independente da direção
    """

    N_ACTIONS = 3
    POS_LOW,  POS_HIGH  = -1.2,  0.6
    VEL_LOW,  VEL_HIGH  = -0.07, 0.07

    _one_hot = {a: np.eye(3)[a] for a in range(3)}

    def __init__(self, env):
        self.env = env
        self.pos_bins = np.linspace(self.POS_LOW, self.POS_HIGH, N_BINS + 1)[1:-1]
        self.vel_bins = np.linspace(self.VEL_LOW, self.VEL_HIGH, N_BINS + 1)[1:-1]

    def get_num_features(self):
        return 8 + self.N_ACTIONS

    def get_num_actions(self):
        return self.N_ACTIONS

    def get_action_one_hot_encoded(self, action):
        return self._one_hot[int(action)]

    def is_terminal_state(self, state):
        return float(state[0]) >= 0.5

    def _norm(self, val, low, high):
        return (val - low) / (high - low)

    def get_features(self, state, action):
        pos, vel = float(state[0]), float(state[1])
        pos_norm = self._norm(pos, self.POS_LOW, self.POS_HIGH)
        vel_norm = self._norm(vel, self.VEL_LOW, self.VEL_HIGH)
        bin_pos  = int(np.digitize(pos, self.pos_bins)) / N_BINS
        bin_vel  = int(np.digitize(vel, self.vel_bins)) / N_BINS
        state_feats = np.array([
            1.0,                      # f0: bias
            pos_norm,                 # f1: posição norm
            vel_norm,                 # f2: velocidade norm
            abs(vel_norm - 0.5),      # f3: magnitude da velocidade
            bin_pos,                  # f4: bin posição
            bin_vel,                  # f5: bin velocidade
            pos_norm ** 2,            # f6: posição²
            float(pos > 0.4),         # f7: próximo ao objetivo
        ])
        return np.concatenate([state_feats, self.get_action_one_hot_encoded(action)])
