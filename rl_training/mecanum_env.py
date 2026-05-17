import torch
import math
from isaaclab.envs import DirectRLEnv
from isaaclab.assets import Articulation
import isaaclab.utils.math as math_utils

from mecanum_env_cfg import MecanumEnvCfg

class MecanumEnv(DirectRLEnv):
    cfg: MecanumEnvCfg

    def __init__(self, cfg: MecanumEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        
        # Action scaling limit (rad/s)
        self.action_scale = 20.0
        
        # Metrics
        self.episode_sums = {
            "rew_dist_reduction": torch.zeros(self.num_envs, device=self.device),
            "rew_goal_reached": torch.zeros(self.num_envs, device=self.device),
        }
        
        # Buffers
        self.prev_dist_to_goal = torch.zeros(self.num_envs, device=self.device)
        
        # Find wheel joints safely AFTER super().__init__ has built the scene
        fl, _ = self._robot.find_joints("wheel_fl_joint")
        fr, _ = self._robot.find_joints("wheel_fr_joint")
        rl, _ = self._robot.find_joints("wheel_rl_joint")
        rr, _ = self._robot.find_joints("wheel_rr_joint")
        
        if len(fl) == 0 or len(fr) == 0 or len(rl) == 0 or len(rr) == 0:
            raise ValueError("Could not find all 4 wheel joints!")
            
        self.wheel_fl_joint = fl[0]
        self.wheel_fr_joint = fr[0]
        self.wheel_rl_joint = rl[0]
        self.wheel_rr_joint = rr[0]
        self.wheel_joint_ids = [self.wheel_fl_joint, self.wheel_fr_joint, self.wheel_rl_joint, self.wheel_rr_joint]

    def _setup_scene(self):
        """Get references to the scene objects created by InteractiveScene."""
        self._robot = self.scene.articulations["robot"]
        self._goal = self.scene["goal"]

    def _pre_physics_step(self, actions: torch.Tensor):
        self.actions = actions.clone()
        
        # Scale network output [-1, 1] to physical joint velocities [-20, 20] rad/s
        target_vels = self.actions * self.action_scale
        
        # Apply the targets to the wheel joints
        self._robot.set_joint_velocity_target(target_vels, joint_ids=self.wheel_joint_ids)

    def _apply_action(self):
        # We handle this in _pre_physics_step directly for velocity control
        pass

    def _get_observations(self) -> dict:
        robot_pos = self._robot.data.root_pos_w[:, :3]
        robot_quat = self._robot.data.root_quat_w
        goal_pos = self._goal.data.root_pos_w[:, :3]
        
        # Compute distances
        dx = goal_pos[:, 0] - robot_pos[:, 0]
        dy = goal_pos[:, 1] - robot_pos[:, 1]
        
        # Current distance for rewards
        self.current_dist_to_goal = torch.sqrt(dx**2 + dy**2)
        
        # Compute yaw error
        robot_yaw = math_utils.euler_xyz_from_quat(robot_quat)[2]
        target_yaw = torch.atan2(dy, dx)
        yaw_error = math_utils.wrap_to_pi(target_yaw - robot_yaw)
        
        # Get velocities
        base_lin_vel = self._robot.data.root_lin_vel_b
        base_ang_vel = self._robot.data.root_ang_vel_b
        wheel_vels = self._robot.data.joint_vel[:, self.wheel_joint_ids]
        
        # 13 dimensions total
        obs = torch.cat([
            dx.unsqueeze(-1),
            dy.unsqueeze(-1),
            yaw_error.unsqueeze(-1),
            base_lin_vel,
            base_ang_vel,
            wheel_vels
        ], dim=-1)
        
        return {"policy": obs}

    def _get_rewards(self) -> torch.Tensor:
        # Distance reduction reward (dense)
        dist_reduction = self.prev_dist_to_goal - self.current_dist_to_goal
        r_dist = dist_reduction * self.cfg.rew_dist_reduction
        
        # Goal reached reward (sparse)
        reached_goal = self.current_dist_to_goal < 0.4
        r_goal = reached_goal.float() * self.cfg.rew_goal_reached
        
        # Time penalty
        r_time = torch.ones(self.num_envs, device=self.device) * self.cfg.penalty_time
        
        # Smoothness penalty
        action_diff = torch.sum(torch.square(self.actions), dim=1)
        r_action = action_diff * self.cfg.penalty_action_diff
        
        # Alive bonus
        r_alive = torch.ones(self.num_envs, device=self.device) * self.cfg.rew_alive
        
        # Total reward
        total_reward = r_dist + r_goal + r_time + r_action + r_alive
        
        # Update metrics and previous state
        self.episode_sums["rew_dist_reduction"] += r_dist
        self.episode_sums["rew_goal_reached"] += r_goal
        self.prev_dist_to_goal = self.current_dist_to_goal.clone()
        
        return total_reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        # Truncation: episode time limit reached
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        
        # Termination: Goal reached
        reached_goal = self.current_dist_to_goal < 0.4
        
        return reached_goal, time_out

    def _reset_idx(self, env_ids: torch.Tensor):
        if len(env_ids) == 0:
            return
            
        super()._reset_idx(env_ids)
            
        # Reset robot to origin
        robot_pos = self._robot.data.default_root_state[env_ids, :3].clone()
        robot_pos[:, 0] += self.scene.env_origins[env_ids, 0]
        robot_pos[:, 1] += self.scene.env_origins[env_ids, 1]
        
        robot_quat = self._robot.data.default_root_state[env_ids, 3:7].clone()
        robot_vel = self._robot.data.default_root_state[env_ids, 7:13].clone()
        
        self._robot.write_root_pose_to_sim(torch.cat([robot_pos, robot_quat], dim=-1), env_ids=env_ids)
        self._robot.write_root_velocity_to_sim(robot_vel, env_ids=env_ids)
        
        # Reset joint states
        joint_pos = self._robot.data.default_joint_pos[env_ids].clone()
        joint_vel = self._robot.data.default_joint_vel[env_ids].clone()
        self._robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)
        
        # Reset goal location (random radius 1.0 to 3.0)
        radii = torch.rand(len(env_ids), device=self.device) * 2.0 + 1.0
        angles = torch.rand(len(env_ids), device=self.device) * 2 * math.pi
        
        goal_pos = self._goal.data.default_root_state[env_ids, :3].clone()
        goal_pos[:, 0] = self.scene.env_origins[env_ids, 0] + radii * torch.cos(angles)
        goal_pos[:, 1] = self.scene.env_origins[env_ids, 1] + radii * torch.sin(angles)
        goal_pos[:, 2] = 0.05
        
        self._goal.write_root_pose_to_sim(torch.cat([goal_pos, self._goal.data.default_root_state[env_ids, 3:7]], dim=-1), env_ids=env_ids)
        
        # Reset tracking buffers
        self.prev_dist_to_goal[env_ids] = radii
        for key in self.episode_sums.keys():
            self.episode_sums[key][env_ids] = 0.0
