# AIRSIM_RL/airsim_yolo_utils.py

import numpy as np
import airsim

try:
    from ultralytics import YOLO
    _YOLO_AVAILABLE = True
except ImportError:
    YOLO = None
    _YOLO_AVAILABLE = False
    print("[airsim_yolo_utils] WARNING: ultralytics not installed. "
          "Буду використовувати тільки depth → lidar без YOLO.")


class YoloDepthProjector:
    """
    Проектор:
      RGB + depth з AirSim → віртуальний 'лідар' (num_rays променів).

    Якщо ultralytics/YOLO недоступний, працює як простий depth→rays
    """

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        num_rays: int = 32,
        max_range: float = 100.0,
    ):
        self.num_rays = num_rays
        self.max_range = max_range

        self.use_yolo = _YOLO_AVAILABLE
        self.model = None

        if self.use_yolo:
            try:
                # маленька, швидка модель
                self.model = YOLO(model_path)
                print(f"[YoloDepthProjector] YOLO model loaded: {model_path}")
            except Exception as e:
                print(f"[YoloDepthProjector] Error loading YOLO model: {e}")
                print("[YoloDepthProjector] Fallback to depth-only rays.")
                self.use_yolo = False

    # ----------------------- AirSim helpers -----------------------

    def _get_rgb_depth(self, client: airsim.MultirotorClient):
        """
        Отримуємо:
          - RGB сцену (ImageType.Scene)
          - depth-карту (ImageType.DepthPlanar)
        """
        responses = client.simGetImages(
            [
                airsim.ImageRequest("0", airsim.ImageType.Scene, False, False),
                airsim.ImageRequest("0", airsim.ImageType.DepthPlanar, True, False),
            ]
        )
        rgb_response = responses[0]
        depth_response = responses[1]

        # --- RGB ---
        img1d = np.frombuffer(rgb_response.image_data_uint8, dtype=np.uint8)
        if img1d.size == 0:
            raise RuntimeError("Empty RGB image from AirSim")
        rgb = img1d.reshape(rgb_response.height, rgb_response.width, 3)

        # --- Depth ---
        depth = airsim.list_to_2d_float_array(
            depth_response.image_data_float,
            depth_response.width,
            depth_response.height,
        )

        return rgb, depth

    # ----------------------- depth → rays -----------------------

    def _depth_to_rays(self, depth: np.ndarray) -> np.ndarray:
        """
        Простий 'depth-лідар':
        - ділимо ширину зображення на num_rays секторів
        - беремо мінімальну глибину в центральній смузі по висоті.
        """
        h, w = depth.shape
        rays = np.ones((self.num_rays,), dtype=np.float32) * self.max_range

        # центральна смуга по вертикалі (щоб не чіпати небо/землю)
        h_min = int(h * 0.3)
        h_max = int(h * 0.7)
        sector_w = max(1, w // self.num_rays)

        for i in range(self.num_rays):
            x_start = i * sector_w
            x_end = w if i == self.num_rays - 1 else (i + 1) * sector_w
            patch = depth[h_min:h_max, x_start:x_end]
            if patch.size == 0:
                continue
            d = float(np.nanmin(patch))
            if d <= 0:
                continue
            rays[i] = min(d, self.max_range)

        return rays

    # ----------------------- YOLO + depth → rays -----------------------

    def _apply_yolo(self, rgb: np.ndarray, depth: np.ndarray, rays: np.ndarray) -> np.ndarray:
        """
        Модифікуємо базові rays з урахуванням YOLO-детекцій:
        - для кожного боксу дивимось мінімальну глибину всередині нього
        - всі сектори, що перекриваються з боксом, отримують
          мінімум(старе_значення, distance_box).
        """
        if not self.use_yolo or self.model is None:
            return rays

        try:
            results = self.model.predict(rgb, verbose=False)[0]
        except Exception as e:
            print(f"[YoloDepthProjector] YOLO inference error: {e}")
            return rays

        if results.boxes is None or len(results.boxes) == 0:
            return rays

        H, W, _ = rgb.shape
        sector_w = max(1, W // self.num_rays)

        boxes_xyxy = results.boxes.xyxy.cpu().numpy()
        confs = results.boxes.conf.cpu().numpy()

        for (x1, y1, x2, y2), conf in zip(boxes_xyxy, confs):
            if conf < 0.3:
                continue

            x1 = int(max(0, min(W - 1, x1)))
            x2 = int(max(0, min(W - 1, x2)))
            y1 = int(max(0, min(H - 1, y1)))
            y2 = int(max(0, min(H - 1, y2)))
            if x2 <= x1 or y2 <= y1:
                continue

            depth_box = depth[y1:y2, x1:x2]
            if depth_box.size == 0:
                continue

            d = float(np.nanmin(depth_box))
            if d <= 0:
                continue
            d = min(d, self.max_range)

            # які сектори перекриваються з боксом?
            ray_start = max(0, x1 // sector_w)
            ray_end = min(self.num_rays - 1, x2 // sector_w)

            for i in range(ray_start, ray_end + 1):
                rays[i] = min(rays[i], d)

        return rays

    # ----------------------- публічний інтерфейс -----------------------

    def get_rays(self, client: airsim.MultirotorClient) -> np.ndarray:
        """
        Основний метод:
          AirSim client → (RGB, depth) → базові rays → (опційно) YOLO → rays.
        """
        try:
            rgb, depth = self._get_rgb_depth(client)
        except Exception as e:
            print(f"[YoloDepthProjector] Error getting images from AirSim: {e}")
            # fallback: все далеко
            return np.ones((self.num_rays,), dtype=np.float32) * self.max_range

        rays = self._depth_to_rays(depth)
        rays = self._apply_yolo(rgb, depth, rays)
        return rays.astype(np.float32)
