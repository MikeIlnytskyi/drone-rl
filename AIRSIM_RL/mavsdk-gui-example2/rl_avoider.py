from __future__ import annotations
import numpy as np
from stable_baselines3 import PPO
import gymnasium as gym



class RLAvoider:

    def __init__(self, num_rays: int = 32, model_path: str | None = None):
        self.num_rays = num_rays
        self.model = None
        # Базова розмірність одного кадру: 32 промені + remaining_x + vx + vy
        self.single_obs_dim = self.num_rays + 3
        self.obs_dim = self.single_obs_dim  # За замовчуванням

        # Буфер для історії кадрів (для FrameStacking)
        self.frame_stack = None
        self.n_stack = 1

        if model_path is not None:
            print(f"[RLAvoider] Loading PPO model from: {model_path}")
            self.model = PPO.load(model_path)
            print("[RLAvoider] Model loaded successfully.")

            # Визначаємо, яку розмірність очікує модель
            self.obs_dim = int(self.model.observation_space.shape[0])
            print(f"[RLAvoider] Model expects obs_dim = {self.obs_dim}")

            # Перевіряємо, чи використовувався FrameStacking при навчанні
            if self.obs_dim > self.single_obs_dim:
                if self.obs_dim % self.single_obs_dim == 0:
                    self.n_stack = self.obs_dim // self.single_obs_dim
                    print(f"[RLAvoider] Detected FrameStacking: k={self.n_stack} frames.")
                    # Ініціалізуємо буфер нулями
                    self.frame_stack = np.zeros((self.n_stack, self.single_obs_dim), dtype=np.float32)
                else:
                    print(
                        f"[RLAvoider] WARNING: Model obs_dim ({self.obs_dim}) is not a multiple of single frame dim ({self.single_obs_dim}). Input will be padded, results may be poor.")

    def _build_obs(self, rays, remaining_x: float, vx: float, vy: float) -> np.ndarray:
        """
        Формує вектор стану одного кадру.
        """
        rays = np.asarray(rays, dtype=np.float32).reshape(-1)

        # Гарантуємо правильний розмір променів
        if rays.shape[0] != self.num_rays:
            rays = np.resize(rays, (self.num_rays,))

        # Формуємо базовий вектор: [rays, remaining_x, vx, vy]
        base_obs = np.concatenate([
            rays,
            np.array([remaining_x, vx, vy], dtype=np.float32)
        ])

        return base_obs.astype(np.float32)

    def update_frame_stack(self, new_obs):
        """Оновлює буфер історії кадрів."""
        if self.frame_stack is None:
            return new_obs

        # Зсуваємо історію назад (викидаємо найстаріший кадр)
        self.frame_stack[:-1] = self.frame_stack[1:]
        # Додаємо новий кадр в кінець
        self.frame_stack[-1] = new_obs
        # Сплющуємо буфер в один довгий вектор
        return self.frame_stack.flatten()

    def get_action(self, rays, remaining_x: float, vx: float, vy: float) -> tuple[float, float]:
        """
        Повертає (dvx, dvy).
        Приймає повний набір даних, необхідний агенту.
        """
        if self.model is None:
            # Простий fallback, якщо модель не завантажилась
            return 0.0, 0.0

        # 1. Будуємо спостереження за поточний кадр
        current_obs = self._build_obs(rays, remaining_x, vx, vy)

        # 2. Оновлюємо стек кадрів і отримуємо повний вектор стану
        final_obs = self.update_frame_stack(current_obs)

        # 3. Якщо розмірність все ще не збігається (наприклад, модель чекає 140, а ми нарахували інше)
        # Це крайній випадок, просто паддимо нулями, щоб не впасти.
        if final_obs.shape[0] != self.obs_dim:
            if final_obs.shape[0] < self.obs_dim:
                pad = self.obs_dim - final_obs.shape[0]
                final_obs = np.pad(final_obs, (0, pad), mode="constant")
            else:
                final_obs = final_obs[:self.obs_dim]

        # 4. Отримуємо дію від моделі
        action, _ = self.model.predict(final_obs, deterministic=True)

        dvx = float(action[0])
        dvy = float(action[1])
        return dvx, dvy