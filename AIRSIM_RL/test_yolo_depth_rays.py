# test_yolo_depth_rays.py

import time
import numpy as np
import airsim

from yolo_depth_rays import YoloDepthRays


def get_camera_bgr(client) -> np.ndarray:
    """
    Зчитує RGB-картинку з AirSim і повертає BGR np.ndarray (H, W, 3).
    Камера: "0", ImageType.Scene.
    """
    responses = client.simGetImages(
        [
            airsim.ImageRequest(
                "0",
                airsim.ImageType.Scene,
                False,   # pixels_as_float
                False,   # compress
            )
        ]
    )
    if not responses or responses[0].height == 0 or responses[0].width == 0:
        print("[test_yolo_depth_rays] WARNING: empty image from AirSim")
        return np.zeros((84, 84, 3), dtype=np.uint8)

    img_resp = responses[0]
    img1d = np.frombuffer(img_resp.image_data_uint8, dtype=np.uint8)
    img_bgr = img1d.reshape(img_resp.height, img_resp.width, 3)
    return img_bgr


def main():
    # --------- 1. Підключення до AirSim ---------
    client = airsim.MultirotorClient()
    client.confirmConnection()
    print("[test_yolo_depth_rays] Connected to AirSim")

    # --------- 2. Ініціалізація YOLO + depth ---------

    yolo_depth = YoloDepthRays(
        yolo_model_path="yolov8n.pt",
        depth_model_type="MiDaS_small",
        num_rays=32,
        max_depth=30.0,
    )
    print("[test_yolo_depth_rays] YoloDepthRays initialized")

    # --------- 3. Беремо кілька кадрів і аналізуємо ---------
    n_iters = 5
    for i in range(n_iters):
        print(f"\n=== ITERATION {i+1}/{n_iters} ===")

        # 3.1. Кадр з камери
        bgr = get_camera_bgr(client)
        h, w, _ = bgr.shape
        print(f"[Frame] shape = {h}x{w}")

        # 3.2. Прогонимо через YoloDepthRays
        t0 = time.time()
        try:
            rays, detections, depth_map = yolo_depth.compute_rays(bgr)
        except Exception as e:
            print(f"[ERROR] yolo_depth.compute_rays failed: {e}")
            continue
        dt = time.time() - t0

        # 3.3. Дебаг-інформація по променях
        rays = np.asarray(rays, dtype=np.float32)
        print(f"[Rays] shape = {rays.shape}, first 10 = {rays[:10]}")
        print(f"[Rays] min = {float(rays.min()):.2f} m, max = {float(rays.max()):.2f} m")

        # 3.4. Детекції (якщо YoloDepthRays їх повертає)
        if detections is not None:
            try:
                n_det = len(detections)
            except TypeError:
                n_det = 0
            print(f"[Detections] count = {n_det}")
        else:
            print("[Detections] None")

        # 3.5. Depth-карта (якщо повертається)
        if depth_map is not None:
            dmin = float(depth_map.min())
            dmax = float(depth_map.max())
            print(f"[Depth] shape = {depth_map.shape}, min = {dmin:.2f}, max = {dmax:.2f}")
        else:
            print("[Depth] None")

        print(f"[Timing] YOLO+depth took {dt:.3f} s")

        time.sleep(0.5)

    print("\n[test_yolo_depth_rays] Done")


if __name__ == "__main__":
    main()
