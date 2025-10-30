import gymnasium as gym
import numpy as np
from dataclasses import replace

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab_assets.robots.shadow_hand import SHADOW_HAND_CFG


# ShadowHand 根部训练平移 + 手指开合
JOINT_ACTION_DIM = 0
ROOT_ACTION_DIM = 3
FINGER_ACTION_DIM = 1
ACTION_DIM = ROOT_ACTION_DIM + FINGER_ACTION_DIM
# 观测量：手掌位置 + 球位置 + 相对位置 + 手指开合量
OBS_DIM = 10


@configclass
class ShadowHandSceneCfg(InteractiveSceneCfg):
    """包含 ShadowHand 与悬浮球体的场景配置。"""

    ground = AssetBaseCfg(
        prim_path="/World/defaultGroundPlane",
        spawn=sim_utils.GroundPlaneCfg(),
    )

    dome_light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(1.0, 1.0, 1.0)),
    )

    ball = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Ball",
        spawn=sim_utils.SphereCfg(
            radius=0.05,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.5, 1.0)),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=True,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=1,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.05),
        ),
    )

    shadow_hand: ArticulationCfg = SHADOW_HAND_CFG.replace(
        prim_path="/World/envs/env_.*/ShadowHand",
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.25),
            rot=(0.0, 0.0, -0.70710678, 0.70710678),
        ),
        spawn=replace(
            SHADOW_HAND_CFG.spawn,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
        ),
    )


@configclass
class ShadowHandEnvCfg(DirectRLEnvCfg):
    """配合 SB3 PPO 训练 ShadowHand 抓球任务的环境配置。"""

    scene: ShadowHandSceneCfg = ShadowHandSceneCfg(num_envs=64, env_spacing=1.5)
    action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(ACTION_DIM,), dtype=np.float32)
    observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(OBS_DIM,), dtype=np.float32)
    state_space = 0

    ball_xy_range: float = 0.0
    ball_z_init: float = 0.05
    ball_palm_offset: tuple[float, float, float] = (0.0, -0.15, 0.15)
    success_tolerance: float = 0.05
    success_bonus: float = 2.0
    reaching_reward_scale: float = 5.0
    action_penalty_scale: float = 0.01
    root_action_scale: tuple[float, float, float] = (0.05, 0.05, 0.05)
    root_position_bounds: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] = (
        (-0.2, 0.2),
        (-0.2, 0.2),
        (-0.25, 0.1),
    )
    auto_reach_speed: float = 0.05
    auto_reach_stop_distance: float = 0.02
    progress_reward_scale: float = 10.0
    step_penalty: float = 0.1
    finger_close_success_threshold: float = 0.8
    auto_grasp_distance: float = 0.06
    auto_grasp_hysteresis: float = 0.01
    auto_grasp_min_finger: float = 0.25
    auto_grasp_max_finger: float = 0.7

    def __post_init__(self):
        super().__post_init__()
        self.decimation = 2
        self.episode_length_s = 6.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.viewer.eye = (2.5, 0.0, 1.5)
        self.viewer.lookat = (0.0, 0.0, 0.5)
