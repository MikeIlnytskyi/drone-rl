# AIRSIM_RL/env_airsim_drone_yolo.py

import gymnasium as gym
import numpy as np
from gymnasium import spaces
import airsim
import time
import csv
import cv2

from yolo_depth_rays import YoloDepthRays

from db_manager import DroneDBManager

class AirSimDroneEnvYOLO(gym.Env):

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        num_rays: int = 32,
        target_x: float = 30.0,
        max_steps: int = 500,
        max_range: float = 30.0,
        db_path: str = "drone_experiments.db"
    ):
        super().__init__()

        self.num_rays = num_rays
        self.TARGET_X = target_x
        self.MAX_STEPS = max_steps
        self.max_range = max_range

        self.last_depth_map = None

        self.obstacles_config = {
            "Cylinder4": 4.0,
            "Cylinder5": 7.0,
            "Cylinder7": 10.0,
            "Cylinder9": 13.0,
            "Cylinder10": 16.0,
            "Cylinder11": 19.0,
            "Cylinder12": 22.0,
            "Cylinder13": 25.0,
        }
        self.obstacle_y_range = (-6, 6)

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

        # --- Отримання референсних значень Z та орієнтації ---
        try:
            # Беремо перший ліпший об'єкт зі списку як зразок
            first_obs_name = list(self.obstacles_config.keys())[0]
            pose = self.client.simGetObjectPose(first_obs_name)
            if not np.isnan(pose.position.z_val):
                self.ref_z = pose.position.z_val
                self.ref_orientation = pose.orientation
                print(f"[Init] Reference Z: {self.ref_z:.2f}, Orientation taken from {first_obs_name}")
            else:
                print(f"[ERROR] Could not get reference pose from {first_obs_name}. Randomization might fail.")
                # Встановлюємо дефолтні значення, якщо не вдалося зчитати
                self.ref_z = -1.48  # Приблизна висота стовпа над землею
                self.ref_orientation = airsim.to_quaternion(0, 0, 0)
        except Exception as e:
            print(f"[ERROR] Init obstacles failed: {e}")
            self.ref_z = -1.48
            self.ref_orientation = airsim.to_quaternion(0, 0, 0)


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

        self.step_duration = 0.2
        self.safe_z = -3.0

        # внутрішній стан епізоду
        self.start_pose = None
        self.current_step = 0
        self.remaining_x = self.TARGET_X
        self.prev_dist_to_target = self.TARGET_X
        self.last_action = np.array([0.0, 0.0], dtype=np.float32)

        # для дебагу (можна використати для візуалізацій)
        self.last_detections = []
        self.last_depth_map = None
        self.last_rays = None


        print(f"[AirSimDroneEnvYOLO] Connecting to database: {db_path}")
        self.db = DroneDBManager(db_path=db_path)
        self.episode_count = 0

        # Буфер для зберігання даних кроків поточного епізоду
        self.current_episode_steps_buffer = []
        self.episode_start_time_ts = 0
        self.episode_start_time_str = ""
        #print(f"[AirSimDroneEnvYOLO] Logging rewards to {self.log_filename}")

        # ---------- НАЛАШТУВАННЯ ВІЗУАЛІЗАЦІЇ ----------
        self.ENABLE_DEBUG_VIEW = True
        if self.ENABLE_DEBUG_VIEW:
            print("[AirSimDroneEnvYOLO] Debug visualization ENABLED. FPS will drop.")
            # Створюємо вікно заздалегідь
            cv2.namedWindow("MiDaS Debug View", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("MiDaS Debug View", 320, 240)
        # -----------------------------------------------

        center_width = 8
        self.center_ray_start = int((self.num_rays - center_width) / 2)
        self.center_ray_end = self.center_ray_start + center_width

        self.head_on_threshold = 0.5

        self.sprint_safe_distance = 5.0  # метрів
        # ---------------------------------------------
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
        self.last_rays = rays

        current_min = np.min(rays)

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


    def _render_debug_view(self):
        if not self.ENABLE_DEBUG_VIEW or self.last_depth_map is None or self.last_rays is None:
            return


        depth_meters = self.last_depth_map

        normalized_depth = (self.max_range - depth_meters) / self.max_range
        normalized_depth = np.clip(normalized_depth, 0.0, 1.0)
        depth_vis_gray = (normalized_depth * 255).astype(np.uint8)
        depth_vis_bgr = cv2.cvtColor(depth_vis_gray, cv2.COLOR_GRAY2BGR)

        H, W = depth_meters.shape
        sector_width = W / self.num_rays

        y_sample = int(H * 0.45)

        for i in range(self.num_rays):
             x_center = int(i * sector_width + sector_width / 2)
             cv2.circle(depth_vis_bgr, (x_center, y_sample), 3, (0, 0, 255), -1)

        rays = self.last_rays

        # ВИПРАВЛЕНО: Беремо перші 16 променів (індекси 0-15)
        text_row1 = "L: " + " ".join([f"{r:.1f}" for r in rays[:16]])
        # ВИПРАВЛЕНО: Беремо наступні 16 променів (індекси 16-31)
        text_row2 = "R: " + " ".join([f"{r:.1f}" for r in rays[16:]])

        # Параметри тексту
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.35
        thickness = 1
        color = (255, 255, 255)

        (text_w1, _), _ = cv2.getTextSize(text_row1, font, font_scale, thickness)
        (text_w2, _), _ = cv2.getTextSize(text_row2, font, font_scale, thickness)
        max_text_w = max(text_w1, text_w2)

        final_W = max(W, max_text_w + 20)

        # --- Частина 3: Створення полотна та розміщення елементів ---
        text_area_height = 60
        final_H = H + text_area_height

        canvas = np.zeros((final_H, final_W, 3), dtype=np.uint8)

        x_offset = (final_W - W) // 2
        canvas[0:H, x_offset:x_offset + W] = depth_vis_bgr

        text_x_padding = 5
        # Рядок 1
        cv2.putText(canvas, text_row1, (text_x_padding, H + 25), font, font_scale, color, thickness)
        # Рядок 2
        cv2.putText(canvas, text_row2, (text_x_padding, H + 50), font, font_scale, color, thickness)

        # --- Частина 4: Показ результату ---
        cv2.imshow("MiDaS Debug View", canvas)
        cv2.waitKey(1)
        # ---------------------------------------------------------

    def _check_collision(self) -> bool:
        col = self.client.simGetCollisionInfo()
        return col.has_collided

    # ======================= gym API =======================

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.episode_count += 1

        self.episode_start_time_ts = time.time()
        self.episode_start_time_str = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.episode_start_time_ts))
        self.current_episode_steps_buffer = []  # Очищаємо буфер кроків

        # --- НОВЕ: Скидання акумуляторів винагород за епізод ---
        self.ep_rewards = {
            "total": 0.0,
            "time_penalty": 0.0,
            "progress": 0.0,
            "obstacle": 0.0,
            'head_on': 0.0,
            'sprint': 0.0,
            'smooth': 0.0,
            'backward': 0.0,
            "collision": 0.0,
            "goal": 0.0,
        }

        # --- НОВЕ: Безпечна Рандомізація перешкод ---
        # Проходимося по нашому конфігураційному словнику
        for name, fixed_x in self.obstacles_config.items():
            # 1. Генеруємо випадкове положення Y (ліво/право)
            random_y = np.random.uniform(self.obstacle_y_range[0], self.obstacle_y_range[1])

            # 2. Створюємо нову позицію для стовпа:
            new_position = airsim.Vector3r(fixed_x, random_y, self.ref_z)

            # Орієнтацію (поворот) залишаємо стандартною
            new_pose = airsim.Pose(new_position, self.ref_orientation)

            # 3. Застосовуємо нову позицію в симуляторі
            try:
                self.client.simSetObjectPose(name, new_pose, True)  # True = телепортація
            except Exception as e:
                print(f"[Warning] Could not move object '{name}': {e}")

        # ----------------------------------------------------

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

        pose_end_step = self._get_pose()

        self._render_debug_view()
        # ---------------- REWARD (Деталізований) ----------------
        # Ми розбиваємо винагороду на компоненти для логування

        r_total = 0.0
        r_time_penalty = 0.0
        r_progress = 0.0
        r_obstacle = 0.0
        r_head_on = 0.0
        r_sprint = 0.0
        #r_smooth = 0.0
        r_backward = 0.0
        r_collision = 0.0
        r_goal = 0.0

        # Gymnasium: окремо terminated / truncated
        terminated = False
        truncated = False
        info = {}
        termination_reason = ""  # Для БД

        # 1) нагорода за "виживання"
        r_time_penalty = -0.1

        # 2) прогрес до цілі по X
        old_dist = self.prev_dist_to_target
        new_dist = abs(self.remaining_x)
        r_progress = (old_dist - new_dist) * 1.5
        self.prev_dist_to_target = new_dist

        # 3) штраф за близькість до перешкод (плавний)
        min_ray = float(np.min(obs[: self.num_rays]))
        r_obstacle = -0.3 / (min_ray + 0.1)

        # --- 4) Штраф за лобове зближення (Head-on) ---
        # Беремо тільки центральні промені (те, що прямо по курсу)
        # Слайс obs[12:20] бере індекси від 12 включно до 20 виключно.
        center_rays = obs[self.center_ray_start: self.center_ray_end]
        min_center_dist = float(np.min(center_rays))

        r_head_on = 0.0
        if min_center_dist < self.head_on_threshold:

            r_head_on = -5.0 * (self.head_on_threshold - min_center_dist)
        # ----------------------------------------------------

        # --- Бонус за спринт (Sprint Bonus) ---
        r_sprint = 0.0

        if min_center_dist > self.sprint_safe_distance and vx_cmd > 0.1:

            r_sprint = 0.4 * vx_cmd
        # ----------------------------------------------


        backward_safe_threshold = 3.0  # метрів

        if vx_cmd < -0.1 and min_center_dist > backward_safe_threshold:

            r_backward = -0.5 * abs(vx_cmd)
        else:

            r_backward = 0.0

        is_collision = self._check_collision()
        # 5) колізія
        if is_collision:
            r_collision = -100.0
            terminated = True
            info["terminated_reason"] = "collision"

        # 6) ціль
        if self.remaining_x <= 0.0:
            r_goal = 100.0
            terminated = True
            info["terminated_reason"] = "goal_reached"

        # 7) обмеження по кроках
        if self.current_step >= self.MAX_STEPS:
            truncated = True
            info["terminated_reason"] = "max_steps"

        # --- Підсумкова винагорода за цей крок ---
        r_total = r_time_penalty + r_progress + r_obstacle + r_head_on + r_sprint + r_collision + r_goal + r_backward

        # --- Накопичення статистики за епізод ---
        self.ep_rewards["total"] += r_total
        self.ep_rewards["time_penalty"] += r_time_penalty
        self.ep_rewards["progress"] += r_progress
        self.ep_rewards["obstacle"] += r_obstacle
        self.ep_rewards['head_on'] += r_head_on
        self.ep_rewards['sprint'] += r_sprint
        self.ep_rewards['backward'] += r_backward
        self.ep_rewards["collision"] += r_collision
        self.ep_rewards["goal"] += r_goal

        # --- БД: Збір покрокових метрик у буфер ---

        step_data = (
            None,  # Placeholder for episode_id
            self.current_step,
            pose_end_step.position.x_val,
            pose_end_step.position.y_val,
            pose_end_step.position.z_val,
            vx_cmd,
            vy_cmd,
            min_ray,
            r_total
        )
        self.current_episode_steps_buffer.append(step_data)
        # ------------------------------------------

        # --- БД: Запис даних в кінці епізоду ---
        if terminated or truncated:
            end_time_ts = time.time()

            # 1. Підготовка даних епізоду
            episode_summary = {
                'start_time_ts': self.episode_start_time_ts,
                'end_time_ts': end_time_ts,
                'start_time_str': self.episode_start_time_str,
                'end_time_str': time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(end_time_ts)),
                'total_steps': self.current_step,
                'total_reward': self.ep_rewards['total'],
                'success': termination_reason == "goal_reached",
                'termination_reason': termination_reason,
                'rewards': self.ep_rewards  # Передаємо словник з деталями
            }

            # 2. Запис епізоду і отримання його ID
            episode_id = self.db.log_episode_summary(episode_summary)

            if episode_id:
                # 3. Оновлення episode_id у буфері кроків і масовий запис
                final_steps_data = []
                for step_tuple in self.current_episode_steps_buffer:
                    # Замінюємо None на реальний episode_id
                    final_steps_data.append((episode_id,) + step_tuple[1:])

                self.db.log_steps_batch(final_steps_data)

                # 4. Запис краш-події, якщо була
                if is_collision:
                    crash_data = {
                        'episode_id': episode_id,
                        'step_num': self.current_step,
                        'pos_x': pose_end_step.position.x_val,
                        'pos_y': pose_end_step.position.y_val,
                        'pos_z': pose_end_step.position.z_val,
                        'min_dist': min_ray
                    }
                    self.db.log_crash_event(crash_data)

        return obs, r_total, terminated, truncated, info

    def render(self, mode="human"):
        # Можна буде винести last_depth_map + last_detections в окреме вікно
        pass

    def close(self):
        if hasattr(self, 'db') and self.db:
            self.db.close()

        if self.ENABLE_DEBUG_VIEW:
            cv2.destroyAllWindows()
        try:
            self.client.armDisarm(False)
            self.client.enableApiControl(False)
        except Exception:
            pass
