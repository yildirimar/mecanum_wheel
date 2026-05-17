import math
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, RigidObjectCfg, AssetBaseCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab.actuators import ImplicitActuatorCfg

import os

# Path to the exported USD we know works safely
ROBOT_USD_PATH = os.path.join(os.path.dirname(__file__), "assets", "mecanum", "mecanum.usd")

MECANUM_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=ROBOT_USD_PATH,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            max_depenetration_velocity=5.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=4,
            solver_velocity_iteration_count=0,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.3),
        joint_pos={".*": 0.0},
        joint_vel={".*": 0.0},
    ),
    actuators={
        "wheels": ImplicitActuatorCfg(
            joint_names_expr=["wheel_.*_joint"],
            effort_limit=400.0,
            velocity_limit=20.0,
            stiffness=0.0,   # 0 stiffness for velocity control
            damping=1000.0,  # High damping for velocity control
        ),
    },
)

@configclass
class MecanumSceneCfg(InteractiveSceneCfg):
    """Configuration for the mecanum robot scene."""
    
    # Do NOT clone collisions here, let DirectRLEnv handle it
    num_envs: int = 1024
    env_spacing: float = 6.0
    
    # 1. Ground plane
    ground = AssetBaseCfg(
        prim_path="/World/defaultGroundPlane",
        spawn=sim_utils.GroundPlaneCfg(size=(100.0, 100.0), color=(0.1, 0.1, 0.1)),
    )

    # 2. Lighting
    dome_light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=1000.0, color=(0.9, 0.9, 0.9)),
    )

    # 3. The Robot
    robot: ArticulationCfg = MECANUM_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    # 4. A visual goal marker (Kinematic, no collisions)
    goal = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Goal",
        spawn=sim_utils.SphereCfg(
            radius=0.35,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0)),
            physics_material=sim_utils.RigidBodyMaterialCfg(),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(1.0, 0.0, 0.05)),
    )

@configclass
class MecanumEnvCfg(DirectRLEnvCfg):
    # Scene settings
    scene: MecanumSceneCfg = MecanumSceneCfg()
    
    sim: SimulationCfg = SimulationCfg(
        dt=1.0 / 60.0,
        render_interval=2,
    )
    
    # Basic RL settings
    decimation = 2           # control frequency = 30Hz
    episode_length_s = 20.0  # 20 seconds max per episode
    
    # 13 dimensions: goal_dx, goal_dy, yaw_error, base_lin_vel(3), base_ang_vel(3), wheel_vel(4)
    observation_space = 13
    action_space = 4          # 4 wheel velocities
    num_states = 0
    
    # V1 Reward Weights - Keep them small and stable
    rew_dist_reduction = 2.0    # Reward for getting closer to the goal
    rew_goal_reached = 10.0     # Bonus for touching the goal
    rew_alive = 0.1             # Small bonus to avoid early termination
    penalty_time = -0.05        # Small penalty for taking too long
    penalty_action_diff = -0.01 # Small penalty to keep actions smooth
