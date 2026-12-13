import numpy as np
from rl.qll_feature_extractor import FeatureExtractor


class CliffWalkingFeatureExtractor(FeatureExtractor):
    """
    Features para CliffWalking-v0 (grade 4×12, 4 ações).

    f0 = bias
    f1 = linha normalizada
    f2 = coluna normalizada
    f3 = distância Manhattan ao objetivo normalizada
    f4 = indicador de célula de penhasco (linha 3, colunas 1-10)
    + one-hot da ação (4 valores)
    """

    ROWS, COLS, N_ACTIONS = 4, 12, 4

    _one_hot = {a: np.eye(4)[a] for a in range(4)}

    def __init__(self, env):
        self.env = env

    def get_num_features(self):
        return 5 + self.N_ACTIONS

    def get_num_actions(self):
        return self.N_ACTIONS

    def get_action_one_hot_encoded(self, action):
        return self._one_hot[action]

    def is_terminal_state(self, state):
        return int(state) == self.ROWS * self.COLS - 1

    def get_features(self, state, action):
        r, c = divmod(int(state), self.COLS)
        row_norm  = r / (self.ROWS - 1)
        col_norm  = c / (self.COLS - 1)
        dist_goal = (abs(self.ROWS - 1 - r) + abs(self.COLS - 1 - c)) / (self.ROWS + self.COLS)
        on_cliff  = float(r == self.ROWS - 1 and 1 <= c <= self.COLS - 2)
        state_feats = np.array([1.0, row_norm, col_norm, dist_goal, on_cliff])
        return np.concatenate([state_feats, self.get_action_one_hot_encoded(action)])
