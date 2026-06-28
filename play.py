import argparse
import sys
import os

os.environ["LOCALAPPDATA"] = r"C:\Projects\ov_localappdata"
os.makedirs(r"C:\Projects\ov_localappdata", exist_ok=True)

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Evaluate Mecanum Robot SB3 policy")
parser.add_argument("--num_envs",   type=int, default=16, help="Number of parallel environments for eval")
parser.add_argument("--checkpoint", type=str, required=True, help="Path to the trained model (.zip)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import torch
from stable_baselines3 import PPO
from isaaclab_rl.sb3 import Sb3VecEnvWrapper

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mecanum_env import MecanumEnv
from mecanum_env_cfg import MecanumEnvCfg

def main():
    print(f"\n[Play SB3] Creating MecanumEnv with {args.num_envs} parallel environments...")
    cfg = MecanumEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.episode_length_s = 60.0 # longer episodes for viewing
    cfg.curriculum_level = 3    # Hard evaluation on Mixed obstacles
    cfg.scene.env_spacing = 15.0
    print("[Play SB3] Evaluation mode: Setting curriculum_level = 3 (Mixed Obstacles)")
    
    env = MecanumEnv(cfg=cfg, render_mode=None)
    vec_env = Sb3VecEnvWrapper(env)
    
    cuda = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Play SB3] Loading model from: {args.checkpoint}")
    model = PPO.load(args.checkpoint, env=vec_env, device=cuda)

    print("\n[Play SB3] Starting evaluation loop... Press Ctrl+C to stop.")
    obs = vec_env.reset()
    try:
        while simulation_app.is_running():
            actions, _ = model.predict(obs, deterministic=True)
            obs, rewards, dones, infos = vec_env.step(actions)
            simulation_app.update()
    except KeyboardInterrupt:
        print("[Play SB3] Evaluation stopped by user.")
    finally:
        simulation_app.close()

if __name__ == "__main__":
    main()
