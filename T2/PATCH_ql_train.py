"""
INSTRUÇÕES — o que adicionar em ql_train.py e qll.py
=====================================================

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
1. Em ql_train.py — imports e environment_dict
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    from rl.environment_cliffwalking import CliffWalkingEnvironment
    from rl.environment_frozenlake   import FrozenLakeEnvironment
    from rl.environment_mountaincar  import MountainCarEnvironment
    from rl.sarsa import SARSAAgent

    environment_dict["CliffWalking-v0"] = CliffWalkingEnvironment
    environment_dict["FrozenLake-v1"]   = FrozenLakeEnvironment
    environment_dict["MountainCar-v0"]  = MountainCarEnvironment

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
2. Em ql_train.py — agente SARSA no AGENT_REGISTRY
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    def _build_sarsa(env, args):
        return SARSAAgent(
            env=env,
            learning_rate=args.learning_rate,
            gamma=args.gamma,
            epsilon_decay_rate=args.epsilon_decay_rate,
            min_epsilon=args.min_epsilon,
            max_epsilon=args.max_epsilon,
            verbose=not args.quiet,
        )

    AGENT_REGISTRY["sarsa"] = AgentSpec(
        build_agent=_build_sarsa,
        train_agent=_train_tabular,
        basename_fn=lambda env_name: f"{env_name.lower()}-sarsa-agent",
        filename_fn=lambda base: f"{base}.pkl",
        label="SARSA",
        default_learning_rate=0.7,
        default_gamma=0.618,
        default_epsilon_decay_rate=0.0001,
        default_max_steps=500,
        default_min_epsilon=0.01,
        default_max_epsilon=1.0,
    )

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
3. Em qll.py — feature_extractors_dict
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    from rl.qll_cliffwalking_feature_extractor import CliffWalkingFeatureExtractor
    from rl.qll_frozenlake_feature_extractor   import FrozenLakeFeatureExtractor
    from rl.qll_mountaincar_feature_extractor  import MountainCarFeatureExtractor

    feature_extractors_dict["CliffWalking-v0"] = CliffWalkingFeatureExtractor
    feature_extractors_dict["FrozenLake-v1"]   = FrozenLakeFeatureExtractor
    feature_extractors_dict["MountainCar-v0"]  = MountainCarFeatureExtractor

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
EXEMPLOS DE USO
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

# 2.1 — tabular nos 3 ambientes
python -m rl.ql_train --agent tabular --env_name Blackjack-v1    --num_episodes 5000
python -m rl.ql_train --agent tabular --env_name CliffWalking-v0 --num_episodes 5000
python -m rl.ql_train --agent tabular --env_name FrozenLake-v1   --num_episodes 5000

# 2.2 — tabular + discretizacao MountainCar
python -m rl.ql_train --agent tabular --env_name MountainCar-v0 --num_episodes 10000 --gamma 0.99 --learning_rate 0.5 --epsilon_decay_rate 0.0003

# 2.3 — linear nos mesmos ambientes
python -m rl.ql_train --agent linear --env_name Blackjack-v1    --num_episodes 5000
python -m rl.ql_train --agent linear --env_name CliffWalking-v0 --num_episodes 5000
python -m rl.ql_train --agent linear --env_name FrozenLake-v1   --num_episodes 5000
python -m rl.ql_train --agent linear --env_name MountainCar-v0  --num_episodes 10000

# 2.4 — SARSA vs Q-learning (Cliff Walking e o mais ilustrativo)
python -m rl.ql_train --agent sarsa   --env_name CliffWalking-v0 --num_episodes 5000
python -m rl.ql_train --agent tabular --env_name CliffWalking-v0 --num_episodes 5000
"""
