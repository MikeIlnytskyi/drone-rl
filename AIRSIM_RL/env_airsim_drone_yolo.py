# AIRSIM_RL/env_airsim_drone_yolo.py

import gymnasium as gym
import numpy as np
from gymnasium import spaces
import airsim
import time

from yolo_depth_rays import YoloDepthRays


class AirSimDroneEnvYOLO(gym.Env):
    """
    Середовище для PPO:
    - сприйняття: 'віртуальний лідар' з RGB-кадру через YoloDepthRays
      (YOLO + MiDaS → num_rays променів відстаней до перешкод)
    - керування: vx, vy в body frame
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        num_rays: int = 32,
        target_x: float = 10.0,
        max_steps: int = 200,
        max_range: float = 30.0,
    ):
        super().__init__()

        self.num_rays = num_rays
        self.TARGET_X = target_x
        self.MAX_STEPS = max_steps
        self.max_range = max_range

        # ---------- YOLO + MiDaS псевдо-лідар ----------

        self.yolo_depth = YoloDepthRays(
            yolo_model_path="yolov8n.pt",
            depth_model_type="MiDaS_small",
            num_rays=self.num_rays,
            max_depth=self.max_range,
        )

        # ---------- Підключення до AirSim ----------
        self.client = airsim.MultirotorClient()
        self.client.confirmConnection()
        print("[AirSimDroneEnvYOLO] Connected")


        obs_dim = self.num_rays + 3
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_dim,),
            dtype=np.float32,
        )

        # ---------------------------
        # ACTION: vx, vy in [-1, 1] м/с (body frame)
        # ---------------------------
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        self.step_duration = 0.2   # скільки секунд тримаємо дію
        self.safe_z = -3.0         # цільова висота (у системі координат AirSim)

        # внутрішній стан епізоду
        self.start_pose = None
        self.current_step = 0
        self.remaining_x = self.TARGET_X
        self.prev_dist_to_target = self.TARGET_X

        # для дебагу (можна використати для візуалізацій)
        self.last_detections = []
        self.last_depth_map = None

    # ======================= helpers =======================

    def _teleport_to_start(self):
        """
        Швидкий reset: телепортуємо дрон одразу в повітря на safe_z.
        """
        start_pose = airsim.Pose(
            airsim.Vector3r(0.0, 0.0, self.safe_z),
            airsim.to_quaternion(0.0, 0.0, 0.0),
        )
        self.client.simSetVehiclePose(start_pose, True)
        self.start_pose = start_pose

        self.current_step = 0
        self.remaining_x = self.TARGET_X
        self.prev_dist_to_target = self.TARGET_X

    def _get_pose(self):
        return self.client.simGetVehiclePose()

    def _get_camera_bgr(self) -> np.ndarray:
        """
        Зчитує RGB-картинку з камери AirSim і повертає як BGR np.ndarray (H,W,3).
        """
        responses = self.client.simGetImages(
            [
                airsim.ImageRequest(
                    "0",
                    airsim.ImageType.Scene,
                    False,
                    False,
                )
            ]
        )
        if not responses or responses[0].height == 0 or responses[0].width == 0:
            # якщо щось пішло не так – повертаємо "порожню" картинку
            return np.zeros((84, 84, 3), dtype=np.uint8)

        img_resp = responses[0]
        img1d = np.frombuffer(img_resp.image_data_uint8, dtype=np.uint8)
        img_bgr = img1d.reshape(img_resp.height, img_resp.width, 3)


        # img_bgr = cv2.resize(img_bgr, (320, 320))
        return img_bgr

    def _get_obs(self) -> np.ndarray:
        # --- 1) беремо кадр з камери ---
        bgr = self._get_camera_bgr()

        # --- 2) запускаємо YOLO + MiDaS → псевдо-лідар ---
        try:
            rays, detections, depth_map = self.yolo_depth.compute_rays(bgr)
        except Exception as e:
            print(f"[AirSimDroneEnvYOLO] compute_rays error: {e}")
            rays = np.ones((self.num_rays,), dtype=np.float32) * self.max_range
            detections = []
            depth_map = None

        self.last_detections = detections
        self.last_depth_map = depth_map

        pose = self._get_pose()
        x = pose.position.x_val

        # прогрес по X від стартової позиції
        progress = x - self.start_pose.position.x_val
        self.remaining_x = self.TARGET_X - progress

        # поточні лінійні швидкості
        kin = self.client.getMultirotorState().kinematics_estimated
        vel = kin.linear_velocity
        vx = vel.x_val
        vy = vel.y_val

        obs = np.concatenate(
            [
                rays.astype(np.float32),
                np.array(
                    [self.remaining_x, vx, vy],
                    dtype=np.float32,
                ),
            ]
        )

        return obs.astype(np.float32)

    def _check_collision(self) -> bool:
        col = self.client.simGetCollisionInfo()
        return col.has_collided

    # ======================= gym API =======================

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        # Повний reset світу
        self.client.reset()
        self.client.enableApiControl(True)
        self.client.armDisarm(True)

        # Миттєво ставимо дрон у повітря
        self._teleport_to_start()

        obs = self._get_obs()
        return obs, {}

    def step(self, action):
        self.current_step += 1

        # обмежуємо дію
        vx_cmd = float(np.clip(action[0], -1.0, 1.0))
        vy_cmd = float(np.clip(action[1], -1.0, 1.0))

        # тримаємо висоту біля safe_z
        pose = self._get_pose()
        z = pose.position.z_val
        vz_cmd = float(np.clip(self.safe_z - z, -0.5, 0.5))

        # рух у body frame
        self.client.moveByVelocityBodyFrameAsync(
            vx_cmd, vy_cmd, vz_cmd, duration=self.step_duration
        ).join()

        # нове спостереження
        obs = self._get_obs()

        # ---------------- REWARD ----------------
        reward = 0.0

        # Gymnasium: окремо terminated / truncated
        terminated = False
        truncated = False
        info = {}

        # 1) нагорода за "виживання"
        reward += 0.05

        # 2) прогрес до цілі по X
        old_dist = self.prev_dist_to_target
        new_dist = abs(self.remaining_x)
        reward += (old_dist - new_dist) * 0.5
        self.prev_dist_to_target = new_dist

        # 3) штраф за близькість до перешкод (плавний)
        min_ray = float(np.min(obs[: self.num_rays]))  # перші num_rays – це наші промені
        reward -= 1.0 / (min_ray + 0.1)

        # 4) колізія
        if self._check_collision():
            reward -= 50.0
            terminated = True
            info["terminated_reason"] = "collision"

        # 5) ціль
        if self.remaining_x <= 0.0:
            reward += 100.0
            terminated = True
            info["terminated_reason"] = "goal_reached"

        # 6) обмеження по кроках
        if self.current_step >= self.MAX_STEPS:
            truncated = True
            info["terminated_reason"] = "max_steps"

        return obs, reward, terminated, truncated, info

    def render(self, mode="human"):
        # Можна буде винести last_depth_map + last_detections в окреме вікно
        pass

    def close(self):
        try:
            self.client.armDisarm(False)
            self.client.enableApiControl(False)
        except Exception:
            pass
