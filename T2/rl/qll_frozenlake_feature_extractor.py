import numpy as np
from rl.qll_feature_extractor import FeatureExtractor


class FrozenLakeFeatureExtractor(FeatureExtractor):
    """
    Features para FrozenLake-v1 (grade 4×4, 4 ações).

    f0 = bias
    f1 = linha normalizada
    f2 = coluna normalizada
    f3 = distância Manhattan ao objetivo normalizada
    + one-hot da ação (4 valores)
    """

    ROWS, COLS, N_ACTIONS = 4, 4, 4

    _one_hot = {a: np.eye(4)[a] for a in range(4)}

    def __init__(self, env):
        self.env = env

    def get_num_features(self):
        return 4 + self.N_ACTIONS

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
        state_feats = np.array([1.0, row_norm, col_norm, dist_goal])
        return np.concatenate([state_feats, self.get_action_one_hot_encoded(action)])
