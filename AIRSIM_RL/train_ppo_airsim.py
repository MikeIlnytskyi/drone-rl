# train_ppo_airsim.py

import os
import sys
import time
from typing import Optional

#import gym
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

# додаємо AIRSIM_RL у sys.path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.append(CURRENT_DIR)

#from env_airsim_drone import AirSimDroneEnv
from env_airsim_drone_yolo import AirSimDroneEnvYOLO as AirSimDroneEnv

# ==========================================
# Debug Callback — показує прогрес тренування
# ==========================================
class DebugCallback(BaseCallback):
    def __init__(self, check_freq=500, verbose=1):
        super().__init__(verbose)
        self.check_freq = check_freq
        self.last_t = None

    def _on_training_start(self):
        self.last_t = time.time()
        print("[DebugCallback] Training started")

    def _on_step(self):
        if self.n_calls % self.check_freq == 0:
            now = time.time()
            dt = now - self.last_t
            self.last_t = now
            print(f"[DebugCallback] steps={self.num_timesteps} (Δt={dt:.2f}s)")
        return True


TOTAL_TIMESTEPS = 200_000
CHECKPOINT_DIR = "./ppo_checkpoints"
CHECKPOINT_PREFIX = "ppo_airsim"
TENSORBOARD_LOG_DIR = "./tb_airsim"


def get_latest_checkpoint() -> Optional[str]:
    if not os.path.exists(CHECKPOINT_DIR):
        return None

    last_path = os.path.join(CHECKPOINT_DIR, f"{CHECKPOINT_PREFIX}_last.zip")
    if os.path.exists(last_path):
        return last_path

    candidates = []
    for fname in os.listdir(CHECKPOINT_DIR):
        if fname.endswith(".zip") and fname.startswith(CHECKPOINT_PREFIX):
            parts = fname.replace(".zip", "").split("_")
            for p in parts:
                if p.isdigit():
                    candidates.append((int(p), fname))

    if not candidates:
        return None

    candidates.sort(key=lambda x: x[0])
    return os.path.join(CHECKPOINT_DIR, candidates[-1][1])


def main():
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)


    def make_env():
        env = AirSimDroneEnv()

        env = Monitor(env, filename=None, allow_early_resets=True)
        return env


    env = DummyVecEnv([make_env])
    print("[train_ppo_airsim] Env created")


    ckpt_path = get_latest_checkpoint()
    if ckpt_path:
        print(f"[train_ppo_airsim] Found checkpoint: {ckpt_path}")
        model = PPO.load(ckpt_path, env=env)
    else:
        print("[train_ppo_airsim] No checkpoints found. Starting NEW training...")
        model = PPO(
            "MlpPolicy",
            env,
            verbose=1,
            tensorboard_log=TENSORBOARD_LOG_DIR,
            n_steps=2048,
            batch_size=64,
            learning_rate=3e-4,
            gamma=0.99,
        )

    # --- автосейв
    checkpoint_callback = CheckpointCallback(
        save_freq=5_000,
        save_path=CHECKPOINT_DIR,
        name_prefix=CHECKPOINT_PREFIX,
    )

    debug_cb = DebugCallback(check_freq=500)

    # --- тренування
    print(f"[train_ppo_airsim] Start learning for {TOTAL_TIMESTEPS} timesteps...")
    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        callback=[checkpoint_callback, debug_cb],
    )

    # --- фінальний "last" чекпоінт
    last_path = os.path.join(CHECKPOINT_DIR, f"{CHECKPOINT_PREFIX}_last")
    model.save(last_path)
    print(f"[train_ppo_airsim] Training finished. Saved final model to {last_path}.zip")


if __name__ == "__main__":
    main()


