# AIRSIM_RL/run_ppo_airsim_eval.py

import os
import sys
import time

import numpy as np
from stable_baselines3 import PPO

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.append(CURRENT_DIR)

from env_airsim_drone_yolo import AirSimDroneEnvYOLO


CHECKPOINT_DIR = os.path.join(CURRENT_DIR, "ppo_checkpoints")
MODEL_NAME = "ppo_airsim_last.zip"
MODEL_PATH = os.path.join(CHECKPOINT_DIR, MODEL_NAME)


def main():
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Не знайдено модель {MODEL_PATH}")
        print("Спочатку запусти train_ppo_airsim.py, щоб натренувати й зберегти агент.")
        return

    # 1. Створюємо середовище
    env = AirSimDroneEnvYOLO()
    print("[run_ppo_airsim_eval] Env created")

    # 2. Завантажуємо PPO-модель
    print(f"[run_ppo_airsim_eval] Loading model from {MODEL_PATH} ...")
    model = PPO.load(MODEL_PATH)
    print("[run_ppo_airsim_eval] Model loaded")

    # 3. Старт епізоду
    obs, info = env.reset()
    done = False
    truncated = False
    total_reward = 0.0
    step_idx = 0

    print("[run_ppo_airsim_eval] Starting evaluation episode...")

    while not (done or truncated):
        step_idx += 1

        action, _ = model.predict(obs, deterministic=True)

        obs, reward, done, truncated, info = env.step(action)
        total_reward += reward

        reason = info.get("terminated_reason", "")
        print(
            f"step={step_idx:03d} | "
            f"reward={reward:7.3f} | total={total_reward:8.3f} | "
            f"done={done} truncated={truncated} reason={reason}"
        )

        time.sleep(0.05)

    print("\n[run_ppo_airsim_eval] Episode finished.")
    print(f"Total reward: {total_reward:.3f}")
    print(f"Terminated reason: {info.get('terminated_reason', 'unknown')}")

    env.close()
    print("[run_ppo_airsim_eval] Env closed")


if __name__ == "__main__":
    main()
