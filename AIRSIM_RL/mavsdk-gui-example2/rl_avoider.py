# rl_avoider.py
from __future__ import annotations

import numpy as np
from stable_baselines3 import PPO


class RLAvoider:
    """
    Обгортка над PPO-моделлю, яка:
    - завантажує модель з .zip
    - приймає lidar + z + remaining_x
    - підганяє вектор obs під розмірність, яку очікує модель
    - повертає (dvx, dvy) для offboard-контролю
    """

    def __init__(self, num_rays: int = 32, model_path: str | None = None):
        self.num_rays = num_rays
        self.model = None

        if model_path is not None:
            print(f"[RLAvoider] Loading PPO model from: {model_path}")
            self.model = PPO.load(model_path)
            print("[RLAvoider] Model loaded successfully.")
            # яку розмірність стану очікує модель
            self.obs_dim = int(self.model.observation_space.shape[0])
            print(f"[RLAvoider] Model expects obs_dim = {self.obs_dim}")
        else:
            print("[RLAvoider] No model_path provided, using heuristic.")
            # fallback: 32 + z + remaining_x
            self.obs_dim = self.num_rays + 2

    def _build_obs(self, lidar, z: float, remaining_x: float) -> np.ndarray:
        """
        Формує вектор стану і автоматично
        доповнює/обрізає до потрібної довжини.
        """
        lidar = np.asarray(lidar, dtype=np.float32).reshape(-1)

        # якщо з якоїсь причини довжина lidar не співпала
        if lidar.shape[0] != self.num_rays:
            print(
                f"[RLAvoider] Warning: lidar len={lidar.shape[0]}, "
                f"expected {self.num_rays}. Resizing."
            )
            lidar = np.resize(lidar, (self.num_rays,))

        base = np.array([z, remaining_x], dtype=np.float32)
        obs = np.concatenate([lidar, base])  # зараз 32 + 2 = 34


        if obs.shape[0] < self.obs_dim:
            pad = self.obs_dim - obs.shape[0]
            obs = np.pad(obs, (0, pad), mode="constant", constant_values=0.0)
        elif obs.shape[0] > self.obs_dim:
            # обрізаємо зайве
            obs = obs[: self.obs_dim]

        return obs.astype(np.float32)

    def get_action(self, lidar, z: float, remaining_x: float) -> tuple[float, float]:
        """
        Повертає (dvx, dvy) для offboard керування.
        Якщо модель не завантажена – простий евристичний fallback.
        """
        if self.model is None:
            # простий хардкод-евристика, щоб не падати
            min_dist = float(np.min(lidar)) if len(lidar) > 0 else 10.0
            if min_dist < 2.0:
                # тікаємо вбік
                return 0.0, 0.5
            else:
                # летимо вперед
                return 0.5, 0.0

        obs = self._build_obs(lidar, z, remaining_x)

        action, _ = self.model.predict(obs, deterministic=True)

        dvx = float(action[0])
        dvy = float(action[1]) if action.shape[0] > 1 else 0.0
        return dvx, dvy

    def fake_lidar(self) -> np.ndarray:

        lidar = np.ones(self.num_rays, dtype=np.float32) * 10.0
        if np.random.rand() < 0.1:
            idx = self.num_rays // 2
            lidar[idx] = 1.5
        return lidar

