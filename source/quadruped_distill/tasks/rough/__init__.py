"""Phases 2 and 3 on rough terrain. Gym IDs (configs in `rough_env_cfg.py`):

    QuadrupedDistill-Rough-Go2-v0                 full teacher
    QuadrupedDistill-Rough-Go2-NoCurriculum-v0    ablation: no terrain curriculum
    QuadrupedDistill-Rough-Go2-SymmetricCritic-v0 ablation: no privileged critic
    QuadrupedDistill-Rough-Go2-Distill-v0         teacher + student observations; also used for evaluation
    QuadrupedDistill-Rough-Go2-Blind-v0           baseline: PPO on student observations, no memory
    QuadrupedDistill-Rough-Go2-BlindGRU-v0        baseline: PPO on student observations, GRU
"""

import gymnasium as gym

from . import agents

for _suffix, _env_cfg, _agent_cfg in (
    ("", "RoughGo2EnvCfg", "RoughGo2PPORunnerCfg"),
    ("-NoCurriculum", "RoughGo2NoCurriculumEnvCfg", "RoughGo2PPORunnerCfg"),
    ("-SymmetricCritic", "RoughGo2SymmetricCriticEnvCfg", "RoughGo2PPORunnerCfg"),
    ("-Distill", "RoughGo2DistillEnvCfg", "RoughGo2PPORunnerCfg"),
    ("-Blind", "RoughGo2BlindEnvCfg", "RoughGo2PPORunnerCfg"),
    ("-BlindGRU", "RoughGo2BlindEnvCfg", "RoughGo2BlindGruPPORunnerCfg"),
):
    gym.register(
        id=f"QuadrupedDistill-Rough-Go2{_suffix}-v0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.rough_env_cfg:{_env_cfg}",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:{_agent_cfg}",
        },
    )
