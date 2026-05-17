import argparse
import sys
import os

os.environ["LOCALAPPDATA"] = r"C:\Projects\ov_localappdata"
os.makedirs(r"C:\Projects\ov_localappdata", exist_ok=True)

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Train Mecanum Robot using Stable-Baselines3")
parser.add_argument("--num_envs", type=int, default=16384, help="Number of parallel environments to run")
parser.add_argument("--max_steps", type=int, default=50000000, help="Max total timesteps")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from isaaclab_rl.sb3 import Sb3VecEnvWrapper

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mecanum_env import MecanumEnv
from mecanum_env_cfg import MecanumEnvCfg

def main():
    print(f"\n[Train SB3] Creating MecanumEnv with {args.num_envs} parallel environments...")
    
    cfg = MecanumEnvCfg()
    cfg.scene.num_envs = args.num_envs
    
    env = MecanumEnv(cfg=cfg, render_mode="rgb_array" if not args.headless else None)
    vec_env = Sb3VecEnvWrapper(env)
    
    logs_dir = os.path.join(os.path.dirname(__file__), "logs")
    print(f"\n[Train SB3] Logs -> {logs_dir}")
    os.makedirs(logs_dir, exist_ok=True)
    
    # Checkpoint callback
    checkpoint_callback = CheckpointCallback(
        save_freq=max(1, 10000 // args.num_envs),
        save_path=os.path.join(logs_dir, "checkpoints"),
        name_prefix="mecanum_sb3"
    )
    
    # Configure PPO (Optimized for massive parallel environments in CPU RAM)
    # SB3 copies to CPU, so we must be extremely conservative with n_steps to protect RAM.
    # 32 steps * 16384 = 524,288 samples (requires ~1-2GB RAM). 
    n_steps = 32
    batch_size = 32768
    
    model = PPO(
        "MlpPolicy",
        vec_env,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=5,
        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.01,
        vf_coef=1.0,
        max_grad_norm=1.0,
        clip_range=0.2,
        policy_kwargs=dict(activation_fn=torch.nn.ELU, net_arch=dict(pi=[256, 128], vf=[256, 128])),
        tensorboard_log=logs_dir,
        device="cuda" if torch.cuda.is_available() else "cpu",
        verbose=1,
    )
    
    print("\n[Train SB3] Starting Stable-Baselines3 training...")
    model.learn(
        total_timesteps=args.max_steps,
        callback=checkpoint_callback,
        tb_log_name="PPO"
    )
    
    model.save(os.path.join(logs_dir, "mecanum_sb3_final"))
    print("\n[Train SB3] Training completed!")

if __name__ == "__main__":
    main()
