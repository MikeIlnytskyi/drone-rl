# yolo_depth_rays.py
# Модуль: YOLO + MiDaS → псевдо-лідар (масив променів)

import cv2
import numpy as np
import torch
from typing import Optional, Tuple


try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None
    print("[yolo_depth_rays] WARNING: ultralytics not installed. YOLO will not work.")


class YoloDepthRays:
    def __init__(
        self,
        yolo_model_path: str = "yolov8n.pt",
        depth_model_type: str = "MiDaS_small",
        num_rays: int = 32,
        max_depth: float = 30.0,
        obstacle_conf_thr: float = 0.3,
        device: Optional[str] = None,
    ):

        self.num_rays = num_rays
        self.max_depth = max_depth
        self.obstacle_conf_thr = obstacle_conf_thr

        # === девайс ===
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        # === YOLO ===
        if YOLO is None:
            raise ImportError(
                "Ultralytics YOLO is not installed. "
                "Install via: pip install ultralytics"
            )
        print(f"[YoloDepthRays] Loading YOLO model from: {yolo_model_path}")
        self.yolo = YOLO(yolo_model_path)

        # === MiDaS (оцінка глибини) ===
        print(f"[YoloDepthRays] Loading MiDaS depth model: {depth_model_type}")
        self.depth_model = torch.hub.load("intel-isl/MiDaS", depth_model_type)
        self.depth_model.to(self.device)
        self.depth_model.eval()

        transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
        if "small" in depth_model_type.lower():
            self.depth_transform = transforms.small_transform
        else:
            self.depth_transform = transforms.dpt_transform

        self.obstacle_class_ids = {
            0, 1, 2, 3, 5, 7, 9, 10, 11, 12, 13, 17, 18, 19,
        }


    def _predict_depth(self, bgr_image: np.ndarray) -> np.ndarray:

        img_rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)

        input_batch = self.depth_transform(img_rgb).to(self.device)

        with torch.no_grad():
            pred = self.depth_model(input_batch)


            if pred.ndim == 2:
                pred = pred.unsqueeze(0).unsqueeze(0)
            elif pred.ndim == 3:
                pred = pred.unsqueeze(1)

            depth = torch.nn.functional.interpolate(
                pred,
                size=img_rgb.shape[:2],
                mode="bicubic",
                align_corners=False,
            ).squeeze(0).squeeze(0)

        depth_np = depth.cpu().numpy()

        d_min = depth_np.min()
        d_max = depth_np.max()
        if d_max - d_min < 1e-6:
            depth_norm = np.ones_like(depth_np, dtype=np.float32)
        else:
            depth_norm = (depth_np - d_min) / (d_max - d_min)


        depth_m = 0.15 + (1.0 - depth_norm) * (self.max_depth - 0.15)
        return depth_m.astype(np.float32)


    def _run_yolo(self, bgr_image: np.ndarray, depth_shape: Tuple[int, int]):

        H, W = depth_shape
        img_rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)

        results = self.yolo(img_rgb, verbose=False)[0]

        detections = []
        obstacles_mask = np.zeros((H, W), dtype=bool)

        if results.boxes is None or len(results.boxes) == 0:
            return detections, obstacles_mask

        boxes = results.boxes.xyxy.cpu().numpy()  # (N,4)
        confs = results.boxes.conf.cpu().numpy()  # (N,)
        clss = results.boxes.cls.cpu().numpy().astype(int)  # (N,)

        for (x1, y1, x2, y2), conf, cls_id in zip(boxes, confs, clss):
            if conf < self.obstacle_conf_thr:
                continue

            det = {
                "bbox": [float(x1), float(y1), float(x2), float(y2)],
                "class_id": int(cls_id),
                "conf": float(conf),
            }
            detections.append(det)

            # якщо клас вважаємо перешкодою – помічаємо його в масці
            if cls_id in self.obstacle_class_ids:
                ix1 = max(0, int(x1))
                iy1 = max(0, int(y1))
                ix2 = min(W - 1, int(x2))
                iy2 = min(H - 1, int(y2))
                obstacles_mask[iy1:iy2 + 1, ix1:ix2 + 1] = True

        return detections, obstacles_mask

    def _depth_to_rays(self, depth_map: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:

        H, W = depth_map.shape
        rays = np.zeros((self.num_rays,), dtype=np.float32)

        sector_width = W // self.num_rays

        # Дивимось на нижню половину кадру
        y_min = int(H * 0.3)
        y_max = int(H * 0.6)

        for i in range(self.num_rays):
            x_start = i * sector_width
            x_end = W if i == self.num_rays - 1 else (i + 1) * sector_width

            patch = depth_map[y_min:y_max, x_start:x_end]


            is_yolo_obstacle = False
            if mask is not None:
                patch_mask = mask[y_min:y_max, x_start:x_end]
                if np.any(patch_mask):
                    # Знайдено перешкоду YOLO! Беремо відстань до неї.
                    vals = patch[patch_mask]
                    is_yolo_obstacle = True

            if not is_yolo_obstacle:
                # YOLO нічого не знайшов, або маски немає.
                # Беремо просто найближчу точку в секторі за даними MiDaS.
                vals = patch

            # Знаходимо мінімальну відстань серед вибраних точок
            d = float(np.min(vals))
            # Обрізаємо до [0, max_depth] про всяк випадок
            rays[i] = np.clip(d, 0.0, self.max_depth)

        return rays

    def compute_rays(self, bgr_image: np.ndarray):

        if bgr_image is None or bgr_image.ndim != 3 or bgr_image.shape[2] != 3:
            raise ValueError("bgr_image має бути (H,W,3) BGR-кадром")

        depth_map = self._predict_depth(bgr_image)
        detections, obstacles_mask = self._run_yolo(bgr_image, depth_map.shape)
        rays = self._depth_to_rays(depth_map, obstacles_mask)

        return rays.astype(np.float32), detections, depth_map
