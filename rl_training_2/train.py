import argparse
import sys
import os

os.environ["LOCALAPPDATA"] = r"C:\Projects\ov_localappdata"
os.makedirs(r"C:\Projects\ov_localappdata", exist_ok=True)

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Train Mecanum Robot using Stable-Baselines3")
parser.add_argument("--num_envs", type=int, default=16384, help="Number of parallel environments to run")
parser.add_argument("--max_steps", type=int, default=50000000, help="Additional timesteps to train for")
parser.add_argument("--resume", action="store_true", help="Resume training from the last saved model")
parser.add_argument("--play", action="store_true", help="Play the trained model (evaluation mode)")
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
    if args.play:
        cfg.curriculum_level = 3  # Evaluate on Mixed combo (the hardest level)
        cfg.scene.env_spacing = 15.0
        print("[Train SB3] Play mode: Setting curriculum_level = 3 (Mixed Obstacles)")
    else:
        cfg.curriculum_level = -1 # Dynamic curriculum during training
        print("[Train SB3] Training mode: Enabling dynamic curriculum (-1)")
    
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
    
    if args.resume:
        resume_path = os.path.join(logs_dir, "mecanum_sb3_final.zip")
        if not os.path.exists(resume_path):
            raise FileNotFoundError(f"No saved model found at {resume_path}. Run without --resume first.")
        print(f"\n[Train SB3] Resuming from {resume_path}")
        model = PPO.load(
            resume_path,
            env=vec_env,
            device="cuda" if torch.cuda.is_available() else "cpu",
        )
        model.set_env(vec_env)
        # Fine-tuning hyperparameters: lower LR and entropy for more precise, deterministic behavior
        model.learning_rate = 8e-5
        model.ent_coef = 0.002
        print(f"[Train SB3] Fine-tuning with lr=8e-5, ent_coef=0.002, goal_radius=0.25m")
    else:
        model = PPO(
            "MlpPolicy",
            vec_env,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=5,
            learning_rate=3e-4,
            gamma=0.99,
            gae_lambda=0.95,
            ent_coef=0.02,  # Balanced: 0.01 caused std collapse, 0.05 caused std explosion to 2.17
            vf_coef=1.0,
            max_grad_norm=1.0,
            clip_range=0.2,
            policy_kwargs=dict(activation_fn=torch.nn.ELU, net_arch=dict(pi=[256, 128], vf=[256, 128])),
            tensorboard_log=logs_dir,
            device="cuda" if torch.cuda.is_available() else "cpu",
            verbose=1,
        )
    
    if args.play:
        print("\n[Train SB3] Playing trained model...")
        play_path = os.path.join(logs_dir, "mecanum_sb3_final.zip")
        if not os.path.exists(play_path):
            raise FileNotFoundError(f"No saved model found at {play_path}.")
        model = PPO.load(play_path, env=vec_env, device="cuda" if torch.cuda.is_available() else "cpu")
        
        obs = vec_env.reset()
        if hasattr(vec_env.unwrapped, "set_debug_vis"):
            vec_env.unwrapped.set_debug_vis(True)
            
        while simulation_app.is_running():
            # Evaluation uses deterministic actions
            actions, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = vec_env.step(actions)
        print("\n[Train SB3] Evaluation completed.")
        return

    print("\n[Train SB3] Starting Stable-Baselines3 training...")
    model.learn(
        total_timesteps=args.max_steps,
        callback=checkpoint_callback,
        tb_log_name="PPO",
        reset_num_timesteps=not args.resume  # Continue iteration count when resuming
    )
    
    model.save(os.path.join(logs_dir, "mecanum_sb3_final"))
    print("\n[Train SB3] Training completed!")

if __name__ == "__main__":
    main()
