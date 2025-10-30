import torch

from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import DirectRLEnv

from .shadow_hand_env_cfg import ACTION_DIM, ROOT_ACTION_DIM, ShadowHandEnvCfg


def quat_apply(quat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """Rotate vector(s) by quaternion(s)."""
    q_vec = quat[..., 1:]
    uv = torch.cross(q_vec, vec, dim=-1)
    uuv = torch.cross(q_vec, uv, dim=-1)
    return vec + 2.0 * (quat[..., :1] * uv + uuv)

ACTUATED_JOINT_NAMES = [
    "robot0_WRJ1",
    "robot0_WRJ0",
    "robot0_FFJ3",
    "robot0_FFJ2",
    "robot0_FFJ1",
    "robot0_MFJ3",
    "robot0_MFJ2",
    "robot0_MFJ1",
    "robot0_RFJ3",
    "robot0_RFJ2",
    "robot0_RFJ1",
    "robot0_LFJ4",
    "robot0_LFJ3",
    "robot0_LFJ2",
    "robot0_LFJ1",
    "robot0_THJ4",
    "robot0_THJ3",
    "robot0_THJ2",
    "robot0_THJ1",
    "robot0_THJ0",
]


class ShadowHandEnv(DirectRLEnv):
    """用于 SB3 PPO 训练的 ShadowHand 抓球环境。"""

    cfg: ShadowHandEnvCfg

    def __init__(self, cfg: ShadowHandEnvCfg, **kwargs):
        super().__init__(cfg, **kwargs)

        self.hand: Articulation = self.scene["shadow_hand"]
        self.ball: RigidObject = self.scene["ball"]

        self.actuated_dof_indices = []
        for joint_name in ACTUATED_JOINT_NAMES:
            if joint_name in self.hand.joint_names:
                self.actuated_dof_indices.append(self.hand.joint_names.index(joint_name))
        if len(self.actuated_dof_indices) == 0:
            raise RuntimeError("Unable to find ShadowHand actuated joint indices.")
        self.actuated_dof_indices.sort()

        self._hand_lower_limits = self.hand.data.soft_joint_pos_limits[..., 0]
        self._hand_upper_limits = self.hand.data.soft_joint_pos_limits[..., 1]

        self._finger_open_target = self.hand.data.default_joint_pos.clone()
        self._finger_closed_target = self._finger_open_target.clone()
        self._finger_closed_target[:, self.actuated_dof_indices] = (
            self._hand_lower_limits[:, self.actuated_dof_indices]
            + 0.8 * (self._hand_upper_limits[:, self.actuated_dof_indices] - self._hand_lower_limits[:, self.actuated_dof_indices])
        )
        self._current_joint_target = self._finger_open_target.clone()
        self._zero_joint_vel = torch.zeros_like(self.hand.data.joint_vel)
        self._success_buffer = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._ball_default_root_state = self.ball.data.default_root_state.clone()

        self._default_root_state = self.hand.data.default_root_state.clone()
        init_pos = torch.tensor(
            self.cfg.scene.shadow_hand.init_state.pos,
            device=self.device,
            dtype=self._default_root_state.dtype,
        ).unsqueeze(0)
        init_rot = torch.tensor(
            self.cfg.scene.shadow_hand.init_state.rot,
            device=self.device,
            dtype=self._default_root_state.dtype,
        ).unsqueeze(0)
        self._base_root_pos = self.scene.env_origins + init_pos
        self._desired_root_pos = self._base_root_pos.clone()
        self._current_root_pos = self._desired_root_pos.clone()
        self._palm_down_quat = init_rot.repeat(self.num_envs, 1)
        self._desired_root_quat = self._palm_down_quat.clone()
        self._root_velocity_zero = torch.zeros_like(self.hand.data.root_state_w[:, 7:])

        self._root_action_scale = torch.tensor(
            self.cfg.root_action_scale, device=self.device, dtype=self._desired_root_pos.dtype
        ).unsqueeze(0)
        bounds = torch.tensor(
            self.cfg.root_position_bounds, device=self.device, dtype=self._desired_root_pos.dtype
        )
        self._root_bounds_lower_offset = bounds[:, 0].unsqueeze(0)
        self._root_bounds_upper_offset = bounds[:, 1].unsqueeze(0)
        # Track the previous ball distance for shaping the progress reward.
        self._prev_palm_dist = torch.zeros(self.num_envs, device=self.device, dtype=self._desired_root_pos.dtype)
        self._finger_command = torch.zeros((self.num_envs, 1), device=self.device, dtype=self.hand.data.joint_pos.dtype)
        self._root_actions_cache = torch.zeros((self.num_envs, ROOT_ACTION_DIM), device=self.device, dtype=self._desired_root_pos.dtype)
        body_names = self.hand.data.body_names
        self._palm_link_index = -1
        for idx, name in enumerate(body_names):
            if "palm" in name.lower():
                self._palm_link_index = idx
                break
        if self._palm_link_index < 0:
            raise RuntimeError("Unable to locate palm body on ShadowHand articulation.")
        root_pos_now = self.hand.data.root_state_w[:, 0:3]
        palm_pos_now = self.hand.data.body_pos_w[:, self._palm_link_index, :]
        self._root_to_palm_offset = palm_pos_now - root_pos_now
        self._palm_offset_initialized = True
        self._ball_local_offset = torch.tensor(
            self.cfg.ball_palm_offset, device=self.device, dtype=self._desired_root_pos.dtype
        ).unsqueeze(0)
        self._auto_grasp_state = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def _setup_scene(self) -> None:
        """场景完全由配置生成，无需额外实体。"""
        return

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        actions = torch.clamp(actions, -1.0, 1.0)
        self.actions = actions

        root_actions = actions[:, :ROOT_ACTION_DIM]
        finger_actions = actions[:, ROOT_ACTION_DIM:]
        self._root_actions_cache = root_actions
        root_delta = root_actions * self._root_action_scale
        target_root_pos = self._current_root_pos + root_delta
        lower_bounds = self._base_root_pos + self._root_bounds_lower_offset
        upper_bounds = self._base_root_pos + self._root_bounds_upper_offset
        clamped_pos = torch.max(torch.min(target_root_pos, upper_bounds), lower_bounds)

        root_pos_now = self.hand.data.root_state_w[:, 0:3]
        palm_pos_now = self.hand.data.body_pos_w[:, self._palm_link_index, :]
        self._root_to_palm_offset = palm_pos_now - root_pos_now
        self._palm_offset_initialized = True
        predicted_palm_pos = clamped_pos + self._root_to_palm_offset

        ball_pos = self.ball.data.root_state_w[:, 0:3]
        delta = ball_pos - predicted_palm_pos
        dist = torch.norm(delta, dim=1, keepdim=True)

        if self.cfg.auto_reach_speed > 0.0:
            # Nudge the palm toward the ball so it closes distance faster than the policy alone.
            safe_dist = torch.clamp(dist, min=1e-6)
            direction = delta / safe_dist
            step = torch.clamp(dist, max=self.cfg.auto_reach_speed)
            auto_step = direction * step
            if self.cfg.auto_reach_stop_distance > 0.0:
                stop_mask = dist <= self.cfg.auto_reach_stop_distance
                auto_step = torch.where(stop_mask, torch.zeros_like(auto_step), auto_step)
            auto_target_palm = predicted_palm_pos + auto_step
            auto_target_root = auto_target_palm - self._root_to_palm_offset
            clamped_pos = torch.max(torch.min(auto_target_root, upper_bounds), lower_bounds)
            predicted_palm_pos = auto_target_palm

        flat_dist = dist.squeeze(-1)
        close_mask = flat_dist <= self.cfg.auto_grasp_distance
        release_mask = flat_dist >= (self.cfg.auto_grasp_distance + self.cfg.auto_grasp_hysteresis)
        self._auto_grasp_state = torch.where(
            close_mask,
            torch.ones_like(self._auto_grasp_state),
            torch.where(release_mask, torch.zeros_like(self._auto_grasp_state), self._auto_grasp_state),
        )

        target_finger = torch.clamp(0.5 * (finger_actions + 1.0), 0.0, 1.0)
        grasp_state = self._auto_grasp_state.unsqueeze(-1).float()
        close_strength = torch.clamp(self.cfg.auto_grasp_distance - flat_dist, min=0.0)
        close_strength = close_strength / max(self.cfg.auto_grasp_distance, 1e-6)
        close_strength = close_strength.unsqueeze(-1) * grasp_state
        auto_close = grasp_state * self.cfg.auto_grasp_min_finger + close_strength * (
            self.cfg.auto_grasp_max_finger - self.cfg.auto_grasp_min_finger
        )
        auto_close = torch.clamp(auto_close, 0.0, 1.0)
        self._finger_command = torch.maximum(target_finger, auto_close)
        self._desired_root_pos = clamped_pos
        self._current_root_pos = self._desired_root_pos
        self._desired_root_quat = self._palm_down_quat

    def _apply_action(self) -> None:
        interp = torch.clamp(self._finger_command, 0.0, 1.0)
        self._current_joint_target = self._finger_open_target + interp * (
            self._finger_closed_target - self._finger_open_target
        )
        self.hand.set_joint_position_target(self._current_joint_target)
        self.hand.set_joint_velocity_target(self._zero_joint_vel)
        root_pose = torch.cat((self._desired_root_pos, self._desired_root_quat), dim=1)
        self.hand.write_root_pose_to_sim(root_pose)
        self.hand.write_root_velocity_to_sim(self._root_velocity_zero)

    def _get_observations(self):
        if not self._palm_offset_initialized:
            root_pos_now = self.hand.data.root_state_w[:, 0:3]
            palm_pos_now = self.hand.data.body_pos_w[:, self._palm_link_index, :]
            self._root_to_palm_offset = palm_pos_now - root_pos_now
            self._palm_offset_initialized = True
        palm_pos = self.hand.data.body_pos_w[:, self._palm_link_index, :]
        ball_pos = self.ball.data.root_state_w[:, 0:3]
        rel_pos = ball_pos - palm_pos

        finger_state = torch.clamp(self._finger_command, 0.0, 1.0)
        obs = torch.cat((palm_pos, ball_pos, rel_pos, finger_state), dim=-1)
        self.obs_buf = {"policy": obs}
        return self.obs_buf

    def _get_rewards(self) -> torch.Tensor:
        palm_pos = self.hand.data.body_pos_w[:, self._palm_link_index, :]
        ball_pos = self.ball.data.root_state_w[:, 0:3]
        dist = torch.norm(ball_pos - palm_pos, dim=1)

        dist_delta = self._prev_palm_dist - dist
        progress_reward = self.cfg.progress_reward_scale * dist_delta
        reach_reward = torch.exp(-self.cfg.reaching_reward_scale * dist)
        action_penalty = self.cfg.action_penalty_scale * torch.sum(self._root_actions_cache**2, dim=1)
        step_penalty = torch.full_like(dist, self.cfg.step_penalty)

        closing = self._finger_command.squeeze(-1) >= self.cfg.finger_close_success_threshold
        self._success_buffer = (dist <= self.cfg.success_tolerance) & closing
        success_bonus = self.cfg.success_bonus * self._success_buffer.float()

        reward = progress_reward + reach_reward - action_penalty - step_penalty + success_bonus
        self._prev_palm_dist = dist
        self.extras["successes"] = self._success_buffer
        return reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        terminated = self._success_buffer.clone()
        time_out = self.episode_length_buf >= self.max_episode_length
        return terminated, time_out

    def _reset_idx(self, env_ids: torch.Tensor | None) -> None:
        super()._reset_idx(env_ids)
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        elif len(env_ids) == 0:
            return

        self._success_buffer[env_ids] = False
        self.actions[env_ids] = 0.0
        default_joint_pos = self.hand.data.default_joint_pos[env_ids]
        default_joint_vel = self._zero_joint_vel[env_ids]
        self._current_joint_target[env_ids] = self._finger_open_target[env_ids]
        self.hand.write_joint_state_to_sim(default_joint_pos, default_joint_vel, env_ids=env_ids)
        self.hand.set_joint_position_target(default_joint_pos, env_ids=env_ids)
        self.hand.set_joint_velocity_target(default_joint_vel, env_ids=env_ids)

        base_root_pos = self._base_root_pos[env_ids]
        self._desired_root_pos[env_ids] = base_root_pos
        self._current_root_pos[env_ids] = base_root_pos
        self._desired_root_quat[env_ids] = self._palm_down_quat[env_ids]
        pose = torch.cat((base_root_pos, self._palm_down_quat[env_ids]), dim=1)
        self.hand.write_root_pose_to_sim(pose, env_ids=env_ids)
        self.hand.write_root_velocity_to_sim(self._root_velocity_zero[env_ids], env_ids=env_ids)

        num_resets = env_ids.shape[0]
        root_pos_now = self.hand.data.root_state_w[env_ids, 0:3]
        palm_pos_after_reset = self.hand.data.body_pos_w[env_ids, self._palm_link_index, :]
        self._root_to_palm_offset[env_ids] = palm_pos_after_reset - root_pos_now
        palm_quat_after_reset = self.hand.data.body_quat_w[env_ids, self._palm_link_index, :]
        local_offset = self._ball_local_offset.repeat(num_resets, 1)
        world_offset = quat_apply(palm_quat_after_reset, local_offset)
        ball_pos_after_reset = palm_pos_after_reset + world_offset
        if self.cfg.ball_xy_range > 0.0:
            xy_noise = (torch.rand((num_resets, 2), device=self.device) - 0.5) * 2.0 * self.cfg.ball_xy_range
            ball_pos_after_reset[:, 0:2] += xy_noise
        ball_pos_after_reset[:, 2] = torch.clamp(ball_pos_after_reset[:, 2], min=self.scene.env_origins[env_ids, 2])
        new_root = self._ball_default_root_state[env_ids].clone()
        new_root[:, :3] = ball_pos_after_reset
        new_root[:, 7:] = 0.0
        self.ball.write_root_state_to_sim(new_root, env_ids=env_ids)
        self.ball.reset(env_ids)
        self._prev_palm_dist[env_ids] = torch.norm(ball_pos_after_reset - palm_pos_after_reset, dim=1)
        self._finger_command[env_ids] = 0.0
        self._root_actions_cache[env_ids] = 0.0
        self._palm_offset_initialized = False
        self._auto_grasp_state[env_ids] = False
