import math
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, RigidObjectCfg, AssetBaseCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.sensors import MultiMeshRayCasterCfg, patterns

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
    env_spacing: float = 15.0
    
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

    # 3b. A physical LiDAR visual model mounted on base_link
    # Z offset must be ABOVE the robot chassis (chassis ~0.15m tall from base_link)
    lidar_visual = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base_link/lidar_sensor_visual",
        spawn=sim_utils.CylinderCfg(
            radius=0.10,
            height=0.08,
            axis='Z',
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.5, 0.0)),  # Bright orange
        ),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.20),  # 20cm above base_link — protrudes above chassis
            rot=(1.0, 0.0, 0.0, 0.0),
        ),
    )

    # 4. A visual goal marker (Kinematic, no collisions)
    goal = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Goal",
        spawn=sim_utils.SphereCfg(
            radius=0.35,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0)),
            physics_material=None,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(1.0, 0.0, 0.05)),
    )

    # 5a. Spawning 3 kinematic cuboid obstacles per environment (Boxes)
    obstacle_1 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Obstacle_1",
        spawn=sim_utils.CuboidCfg(
            size=(0.6, 0.6, 0.8),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0)),
            physics_material=None,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -10.0)), # Reset handles position
    )

    obstacle_2 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Obstacle_2",
        spawn=sim_utils.CuboidCfg(
            size=(0.6, 0.6, 0.8),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0)),
            physics_material=None,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -10.0)),
    )

    obstacle_3 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Obstacle_3",
        spawn=sim_utils.CuboidCfg(
            size=(0.6, 0.6, 0.8),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0)),
            physics_material=None,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -10.0)),
    )

    # 5b. Spawning 3 kinematic cylinder obstacles per environment (Cylinders)
    cylinder_1 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cylinder_1",
        spawn=sim_utils.CylinderCfg(
            radius=0.3,
            height=0.8,
            axis='Z',
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.5, 0.0)),
            physics_material=None,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -10.0)),
    )

    cylinder_2 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cylinder_2",
        spawn=sim_utils.CylinderCfg(
            radius=0.3,
            height=0.8,
            axis='Z',
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.5, 0.0)),
            physics_material=None,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -10.0)),
    )

    cylinder_3 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cylinder_3",
        spawn=sim_utils.CylinderCfg(
            radius=0.3,
            height=0.8,
            axis='Z',
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.5, 0.0)),
            physics_material=None,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -10.0)),
    )

    # 5c. Spawning 3 kinematic wall obstacles per environment (Walls)
    wall_1 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Wall_1",
        spawn=sim_utils.CuboidCfg(
            size=(1.5, 0.2, 0.8),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.5, 0.0, 0.8)),
            physics_material=None,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -10.0)),
    )

    wall_2 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Wall_2",
        spawn=sim_utils.CuboidCfg(
            size=(1.5, 0.2, 0.8),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.5, 0.0, 0.8)),
            physics_material=None,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -10.0)),
    )

    wall_3 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Wall_3",
        spawn=sim_utils.CuboidCfg(
            size=(1.5, 0.2, 0.8),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.5, 0.0, 0.8)),
            physics_material=None,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -10.0)),
    )

    # 6. RayCaster LiDAR Configuration (Mounted on base_link)
    lidar = MultiMeshRayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base_link",
        offset=MultiMeshRayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.05)),
        ray_alignment="yaw",
        pattern_cfg=patterns.LidarPatternCfg(
            channels=1,
            vertical_fov_range=(0.0, 0.0),
            horizontal_fov_range=(-180.0, 180.0),
            horizontal_res=10.0, # 36 rays total
        ),
        debug_vis=True,
        max_distance=5.0,
        mesh_prim_paths=[
            MultiMeshRayCasterCfg.RaycastTargetCfg(prim_expr="{ENV_REGEX_NS}/Obstacle_1", track_mesh_transforms=True),
            MultiMeshRayCasterCfg.RaycastTargetCfg(prim_expr="{ENV_REGEX_NS}/Obstacle_2", track_mesh_transforms=True),
            MultiMeshRayCasterCfg.RaycastTargetCfg(prim_expr="{ENV_REGEX_NS}/Obstacle_3", track_mesh_transforms=True),
            MultiMeshRayCasterCfg.RaycastTargetCfg(prim_expr="{ENV_REGEX_NS}/Cylinder_1", track_mesh_transforms=True),
            MultiMeshRayCasterCfg.RaycastTargetCfg(prim_expr="{ENV_REGEX_NS}/Cylinder_2", track_mesh_transforms=True),
            MultiMeshRayCasterCfg.RaycastTargetCfg(prim_expr="{ENV_REGEX_NS}/Cylinder_3", track_mesh_transforms=True),
            MultiMeshRayCasterCfg.RaycastTargetCfg(prim_expr="{ENV_REGEX_NS}/Wall_1", track_mesh_transforms=True),
            MultiMeshRayCasterCfg.RaycastTargetCfg(prim_expr="{ENV_REGEX_NS}/Wall_2", track_mesh_transforms=True),
            MultiMeshRayCasterCfg.RaycastTargetCfg(prim_expr="{ENV_REGEX_NS}/Wall_3", track_mesh_transforms=True),
        ],
    )

@configclass
class MecanumEnvCfg(DirectRLEnvCfg):
    # Scene settings
    scene: MecanumSceneCfg = MecanumSceneCfg()
    
    curriculum_level: int = -1  # -1: Dynamic, 0: Single Wall, 1: Boxes, 2: Cylinders, 3: Walls, 4: Mixed
    
    sim: SimulationCfg = SimulationCfg(

        dt=1.0 / 60.0,
        render_interval=2,
    )
    
    # Basic RL settings
    decimation = 2           # control frequency = 30Hz
    episode_length_s = 20.0  # 20 seconds max per episode
    
    # 49 dimensions: [dx, dy, yaw_error, lin_vel(3), ang_vel(3), wheel_vel(4)] (13 dims) + [lidar_rays(36)] (36 dims)
    observation_space = 49
    action_space = 4          # 4 wheel velocities
    num_states = 0
    
    goal_radius = 0.25          # Distance threshold to consider goal reached
    obstacle_safety_dist = 0.5  # Distance within which proximity penalty kicks in
    collision_dist = 0.22       # Distance at which robot is considered to have collided
    
    # V3 Reward Weights
    rew_dist_reduction = 2.0    # Reward for getting closer (gated by alignment factor)
    rew_goal_reached = 50.0     # Massive bonus for touching the goal
    penalty_time = -0.05        # Small penalty for taking too long (forces movement)
    penalty_action_diff = -0.01 # Small penalty to keep actions smooth
    
    # Obstacle avoidance rewards
    penalty_collision = -20.0   # Large penalty for crashing
    penalty_proximity = -0.5    # Penalty for getting too close to obstacles (per step scaling)
