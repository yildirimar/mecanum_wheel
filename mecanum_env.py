import torch
import math
from isaaclab.envs import DirectRLEnv
from isaaclab.assets import Articulation, RigidObject
from isaaclab.sensors import MultiMeshRayCaster
import isaaclab.utils.math as math_utils

try:
    from omni.isaac.debug_draw import _debug_draw
except ImportError:
    _debug_draw = None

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
            "rew_collision": torch.zeros(self.num_envs, device=self.device),
            "rew_proximity": torch.zeros(self.num_envs, device=self.device),
        }
        
        # Buffers
        self.prev_dist_to_goal = torch.zeros(self.num_envs, device=self.device)
        self.current_dist_to_goal = torch.zeros(self.num_envs, device=self.device)
        self.has_collided = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        
        # Step counter for curriculum learning
        self.global_step_counter = 0
        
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
        
        # Retrieve references to all obstacle types
        self._obstacle_1 = self.scene["obstacle_1"]
        self._obstacle_2 = self.scene["obstacle_2"]
        self._obstacle_3 = self.scene["obstacle_3"]
        
        self._cylinder_1 = self.scene["cylinder_1"]
        self._cylinder_2 = self.scene["cylinder_2"]
        self._cylinder_3 = self.scene["cylinder_3"]
        
        self._wall_1 = self.scene["wall_1"]
        self._wall_2 = self.scene["wall_2"]
        self._wall_3 = self.scene["wall_3"]
        
        # Lists of obstacle groups for easy access
        self._boxes = [self._obstacle_1, self._obstacle_2, self._obstacle_3]
        self._cylinders = [self._cylinder_1, self._cylinder_2, self._cylinder_3]
        self._walls = [self._wall_1, self._wall_2, self._wall_3]
        
        # Instantiate and register the MultiMeshRayCaster LiDAR sensor
        self._lidar = MultiMeshRayCaster(self.cfg.scene.lidar)
        self.scene.sensors["lidar"] = self._lidar
        
        # Acquire debug draw interface safely
        self.draw_interface = None
        if _debug_draw is not None:
            try:
                self.draw_interface = _debug_draw.acquire_debug_draw_interface()
            except Exception as e:
                print(f"[Warning] Could not acquire debug draw interface: {e}")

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
        # Increment global step counter by the number of environments (once per step)
        self.global_step_counter += self.num_envs
        
        robot_pos = self._robot.data.root_pos_w[:, :3]
        robot_quat = self._robot.data.root_quat_w
        goal_pos = self._goal.data.root_pos_w[:, :3]
        
        # Compute global goal vector
        dx = goal_pos[:, 0] - robot_pos[:, 0]
        dy = goal_pos[:, 1] - robot_pos[:, 1]
        
        # Current distance for rewards
        self.current_dist_to_goal = torch.sqrt(dx**2 + dy**2)
        
        # Yaw error: angle between robot nose and target direction
        robot_yaw = math_utils.euler_xyz_from_quat(robot_quat)[2]
        target_yaw = torch.atan2(dy, dx)
        self.yaw_error = math_utils.wrap_to_pi(target_yaw - robot_yaw)
        
        # Get velocities
        base_lin_vel = self._robot.data.root_lin_vel_b
        base_ang_vel = self._robot.data.root_ang_vel_b
        wheel_vels = self._robot.data.joint_vel[:, self.wheel_joint_ids]
        
        # Process LiDAR distance measurements
        # self._lidar.data.pos_w has shape (N, 3)
        # self._lidar.data.ray_hits_w has shape (N, 36, 3)
        sensor_pos = self._lidar.data.pos_w.unsqueeze(1) # (N, 1, 3)
        ray_hits = self._lidar.data.ray_hits_w # (N, 36, 3)
        self.lidar_distances = torch.norm(ray_hits - sensor_pos, dim=-1) # (N, 36)
        
        # Replace inf (no hit) with max_distance to prevent NaN in Neural Network
        self.lidar_distances = torch.where(
            torch.isinf(self.lidar_distances), 
            torch.tensor(self.cfg.scene.lidar.max_distance, device=self.device), 
            self.lidar_distances
        )
        
        # Pre-compute collision state for _get_dones()
        min_dist = torch.min(self.lidar_distances, dim=-1)[0] # (N,)
        self.has_collided = min_dist < self.cfg.collision_dist
        
        # 49 dimensions: [dx, dy, yaw_error, lin_vel(3), ang_vel(3), wheel_vel(4)] (13 dims) + [lidar_rays(36)] (36 dims)
        obs = torch.cat([
            dx.unsqueeze(-1),
            dy.unsqueeze(-1),
            self.yaw_error.unsqueeze(-1),
            base_lin_vel,
            base_ang_vel,
            wheel_vels,
            self.lidar_distances
        ], dim=-1)
        
        return {"policy": obs}

    def _get_rewards(self) -> torch.Tensor:
        # Distance reduction reward — no alignment gate for mecanum (omnidirectional drive can strafe)
        dist_reduction = self.prev_dist_to_goal - self.current_dist_to_goal
        r_dist = dist_reduction * self.cfg.rew_dist_reduction
        
        # Goal reached reward (sparse)
        reached_goal = self.current_dist_to_goal < self.cfg.goal_radius
        r_goal = reached_goal.float() * self.cfg.rew_goal_reached
        
        # Obstacle proximity and collision detection
        # self.lidar_distances has shape (N, 36)
        min_dist = torch.min(self.lidar_distances, dim=-1)[0] # (N,)
        
        # 1. Collision detection
        r_collision = self.has_collided.float() * self.cfg.penalty_collision
        
        # 2. Smooth obstacle proximity penalty
        proximity_factor = torch.clamp((self.cfg.obstacle_safety_dist - min_dist) / self.cfg.obstacle_safety_dist, min=0.0, max=1.0)
        r_proximity = proximity_factor * self.cfg.penalty_proximity
        
        # Time penalty
        r_time = torch.ones(self.num_envs, device=self.device) * self.cfg.penalty_time
        
        # Smoothness penalty
        action_diff = torch.sum(torch.square(self.actions), dim=1)
        r_action = action_diff * self.cfg.penalty_action_diff
        
        # Total reward
        total_reward = r_dist + r_goal + r_collision + r_proximity + r_time + r_action
        
        # Update metrics and previous state
        self.episode_sums["rew_dist_reduction"] += r_dist
        self.episode_sums["rew_goal_reached"] += r_goal
        self.episode_sums["rew_collision"] += r_collision
        self.episode_sums["rew_proximity"] += r_proximity
        self.prev_dist_to_goal = self.current_dist_to_goal.clone()
        
        return total_reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        # Truncation: episode time limit reached
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        
        # Termination: Goal reached or collided
        reached_goal = self.current_dist_to_goal < self.cfg.goal_radius
        died = self.has_collided
        
        return reached_goal | died, time_out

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
        
        # Reset goal location (random radius 3.5 to 5.5)
        radii = torch.rand(len(env_ids), device=self.device) * 2.0 + 3.5
        angles = torch.rand(len(env_ids), device=self.device) * 2 * math.pi
        
        goal_pos = self._goal.data.default_root_state[env_ids, :3].clone()
        goal_pos[:, 0] = self.scene.env_origins[env_ids, 0] + radii * torch.cos(angles)
        goal_pos[:, 1] = self.scene.env_origins[env_ids, 1] + radii * torch.sin(angles)
        goal_pos[:, 2] = 0.05
        
        self._goal.write_root_pose_to_sim(torch.cat([goal_pos, self._goal.data.default_root_state[env_ids, 3:7]], dim=-1), env_ids=env_ids)
        
        # Determine curriculum level for these environments
        num_resets = len(env_ids)
        env_origins_reset = self.scene.env_origins[env_ids]
        
        if self.cfg.curriculum_level != -1:
            env_levels = torch.full((num_resets,), self.cfg.curriculum_level, dtype=torch.long, device=self.device)
        else:
            # Level 0 (scattered boxes):     0      ->  12.5M steps
            # Level 1 (scattered cylinders): 12.5M  ->  25M  steps
            # Level 2 (scattered walls):     25M    ->  37.5M steps
            # Level 3 (mixed):               37.5M+ -> forever
            if self.global_step_counter < 12500000:
                level = 0
            elif self.global_step_counter < 25000000:
                level = 1
            elif self.global_step_counter < 37500000:
                level = 2
            else:
                level = 3
            env_levels = torch.full((num_resets,), level, dtype=torch.long, device=self.device)

        # For Level 3 (Mixed), randomize per-env obstacle type: 0=boxes, 1=cyl, 2=walls, 3=multi-mix
        is_mixed = (env_levels == 3)
        if is_mixed.any():
            mixed_choices = torch.randint(0, 4, (num_resets,), device=self.device)
            env_active_type = torch.where(is_mixed, mixed_choices, env_levels)
        else:
            env_active_type = env_levels.clone()

        # --- Regular obstacle positions (polar spread around inner ring) ---
        radii_obs = torch.rand(num_resets, device=self.device) * 1.4 + 1.8  # 1.8m to 3.2m
        angles_obs1 = torch.rand(num_resets, device=self.device) * 2 * math.pi
        angles_obs2 = angles_obs1 + 2 * math.pi / 3 + (torch.rand(num_resets, device=self.device) * 0.5 - 0.25)
        angles_obs3 = angles_obs1 + 4 * math.pi / 3 + (torch.rand(num_resets, device=self.device) * 0.5 - 0.25)

        obs1_pos = env_origins_reset[:, 0:3].clone()
        obs1_pos[:, 0] += radii_obs * torch.cos(angles_obs1)
        obs1_pos[:, 1] += radii_obs * torch.sin(angles_obs1)
        obs1_pos[:, 2] = 0.4

        obs2_pos = env_origins_reset[:, 0:3].clone()
        obs2_pos[:, 0] += radii_obs * torch.cos(angles_obs2)
        obs2_pos[:, 1] += radii_obs * torch.sin(angles_obs2)
        obs2_pos[:, 2] = 0.4

        obs3_pos = env_origins_reset[:, 0:3].clone()
        obs3_pos[:, 0] += radii_obs * torch.cos(angles_obs3)
        obs3_pos[:, 1] += radii_obs * torch.sin(angles_obs3)
        obs3_pos[:, 2] = 0.4

        # Push obstacles away from goal and origin to avoid blocking
        eps = 1e-6
        for obs_pos in [obs1_pos, obs2_pos, obs3_pos]:
            dx_g = obs_pos[:, 0] - goal_pos[:, 0]
            dy_g = obs_pos[:, 1] - goal_pos[:, 1]
            dist_to_goal = torch.sqrt(dx_g**2 + dy_g**2)
            too_close_goal = dist_to_goal < 1.2
            push_factor = (1.2 - dist_to_goal) / (dist_to_goal + eps)
            obs_pos[too_close_goal, 0] += dx_g[too_close_goal] * push_factor[too_close_goal]
            obs_pos[too_close_goal, 1] += dy_g[too_close_goal] * push_factor[too_close_goal]

            dist_to_origin = torch.sqrt(
                (obs_pos[:, 0] - env_origins_reset[:, 0])**2 +
                (obs_pos[:, 1] - env_origins_reset[:, 1])**2
            )
            too_close_origin = dist_to_origin < 1.2
            push_origin_factor = (1.2 - dist_to_origin) / (dist_to_origin + eps)
            obs_pos[too_close_origin, 0] += (obs_pos[too_close_origin, 0] - env_origins_reset[too_close_origin, 0]) * push_origin_factor[too_close_origin]
            obs_pos[too_close_origin, 1] += (obs_pos[too_close_origin, 1] - env_origins_reset[too_close_origin, 1]) * push_origin_factor[too_close_origin]

        # Underground pose for disabled obstacles
        underground_pos = env_origins_reset[:, 0:3].clone()
        underground_pos[:, 2] = -10.0

        # Initialize all 9 obstacle position buffers to underground
        box1_pose = underground_pos.clone()
        box2_pose = underground_pos.clone()
        box3_pose = underground_pos.clone()
        cyl1_pose = underground_pos.clone()
        cyl2_pose = underground_pos.clone()
        cyl3_pose = underground_pos.clone()
        wall1_pose = underground_pos.clone()
        wall2_pose = underground_pos.clone()
        wall3_pose = underground_pos.clone()

        # Default quaternion (identity) for all obstacles
        default_quat = self._obstacle_1.data.default_root_state[env_ids, 3:7]

        # Level 0: Three scattered boxes
        is_box = (env_active_type == 0)
        box1_pose[is_box] = obs1_pos[is_box]
        box2_pose[is_box] = obs2_pos[is_box]
        box3_pose[is_box] = obs3_pos[is_box]

        # Level 1: Three scattered cylinders
        is_cyl = (env_active_type == 1)
        cyl1_pose[is_cyl] = obs1_pos[is_cyl]
        cyl2_pose[is_cyl] = obs2_pos[is_cyl]
        cyl3_pose[is_cyl] = obs3_pos[is_cyl]

        # Level 2: Three scattered walls
        is_wall = (env_active_type == 2)
        wall1_pose[is_wall] = obs1_pos[is_wall]
        wall2_pose[is_wall] = obs2_pos[is_wall]
        wall3_pose[is_wall] = obs3_pos[is_wall]

        # Level 3 multi-mix: 1 box + 1 cylinder + 1 wall
        is_mix = (env_active_type == 3)
        box1_pose[is_mix] = obs1_pos[is_mix]
        cyl2_pose[is_mix] = obs2_pos[is_mix]
        wall3_pose[is_mix] = obs3_pos[is_mix]

        # Write all obstacle poses to simulation
        self._obstacle_1.write_root_pose_to_sim(torch.cat([box1_pose, default_quat], dim=-1), env_ids=env_ids)
        self._obstacle_2.write_root_pose_to_sim(torch.cat([box2_pose, default_quat], dim=-1), env_ids=env_ids)
        self._obstacle_3.write_root_pose_to_sim(torch.cat([box3_pose, default_quat], dim=-1), env_ids=env_ids)
        self._cylinder_1.write_root_pose_to_sim(torch.cat([cyl1_pose, default_quat], dim=-1), env_ids=env_ids)
        self._cylinder_2.write_root_pose_to_sim(torch.cat([cyl2_pose, default_quat], dim=-1), env_ids=env_ids)
        self._cylinder_3.write_root_pose_to_sim(torch.cat([cyl3_pose, default_quat], dim=-1), env_ids=env_ids)
        self._wall_1.write_root_pose_to_sim(torch.cat([wall1_pose, default_quat], dim=-1), env_ids=env_ids)
        self._wall_2.write_root_pose_to_sim(torch.cat([wall2_pose, default_quat], dim=-1), env_ids=env_ids)
        self._wall_3.write_root_pose_to_sim(torch.cat([wall3_pose, default_quat], dim=-1), env_ids=env_ids)

        # Reset tracking buffers
        self.prev_dist_to_goal[env_ids] = radii
        for key in self.episode_sums.keys():
            self.episode_sums[key][env_ids] = 0.0


    def _set_debug_vis_impl(self, debug_vis: bool):
        # Pass the debug_vis flag to the LiDAR so it draws the rays
        self._lidar.set_debug_vis(debug_vis)

    def _debug_vis_callback(self, event):
        if self.draw_interface is not None:
            try:
                # self._lidar.data.pos_w is shape (N, 3)
                # self._lidar.data.ray_hits_w is shape (N, 36, 3)
                sensor_pos = self._lidar.data.pos_w.cpu().numpy()
                ray_hits = self._lidar.data.ray_hits_w.cpu().numpy()
                
                starts = []
                ends = []
                colors = []
                widths = []
                
                # Draw for all environments
                for env_idx in range(self.num_envs):
                    sp = sensor_pos[env_idx]
                    hits = ray_hits[env_idx]
                    
                    for ray_idx in range(hits.shape[0]):
                        hit_p = hits[ray_idx]
                        dist = math.sqrt(sum((sp[k] - hit_p[k])**2 for k in range(3)))
                        
                        starts.append(sp.tolist())
                        ends.append(hit_p.tolist())
                        
                        # Warning: Vibrant Red if obstacle is within 0.6m, else Translucent Cyan
                        if dist < 0.6:
                            colors.append((1.0, 0.0, 0.0, 1.0))
                            widths.append(2.0)
                        else:
                            colors.append((0.0, 0.8, 1.0, 0.5))
                            widths.append(1.0)
                
                self.draw_interface.clear_lines()
                self.draw_interface.draw_lines(starts, ends, colors, widths)
            except Exception as e:
                # Silently catch drawing errors to prevent simulator crash
                pass


