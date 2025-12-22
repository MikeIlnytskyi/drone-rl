import asyncio
import airsim
import numpy as np


class DroneController:
    def __init__(self):
        self.client = airsim.MultirotorClient()
        self._is_connected = False
        self._client_lock = asyncio.Lock()
        self.start_z = 0.0

    async def connect(self):
        print("[DroneController] Connecting directly to AirSim client...")
        loop = asyncio.get_event_loop()
        try:
            async with self._client_lock:
                await loop.run_in_executor(None, self.client.confirmConnection)
                self.client.enableApiControl(True)
                state = await loop.run_in_executor(None, self.client.getMultirotorState)
                self.start_z = state.kinematics_estimated.position.z_val

            self._is_connected = True
            print(f"[DroneController] Connected! Ground level set to Z={self.start_z:.2f}")
        except Exception as e:
            print(f"[DroneController] Connection failed: {e}")
            self._is_connected = False
            raise e

    def is_connected(self):
        return self._is_connected

    # --- ВИПРАВЛЕНИЙ RESET ---
    async def reset_simulator(self):
        """Скидає симулятор і готує дрон до польоту."""
        print("[DroneController] Resetting simulator...")
        loop = asyncio.get_event_loop()
        async with self._client_lock:
            # Використовуємо безпечніший синтаксис передачі аргументів
            await loop.run_in_executor(None, self.client.reset)
            await loop.run_in_executor(None, self.client.enableApiControl, True)
            await loop.run_in_executor(None, self.client.armDisarm, True)

            # Оновлюємо рівень землі після ресету
            state = await loop.run_in_executor(None, self.client.getMultirotorState)
            self.start_z = state.kinematics_estimated.position.z_val

        print(f"[DroneController] Reset complete. Ground Z={self.start_z:.2f}")
        # Одразу злітаємо після ресету
        await self.arm_and_takeoff(3.0)

    # --- Методи для отримання телеметрії ---

    async def get_multirotor_state(self):
        loop = asyncio.get_event_loop()
        async with self._client_lock:
            return await loop.run_in_executor(None, self.client.getMultirotorState)

    async def get_position_data(self):
        state = await self.get_multirotor_state()
        current_z = state.kinematics_estimated.position.z_val
        altitude_agl = self.start_z - current_z

        loop = asyncio.get_event_loop()
        async with self._client_lock:
            gps_data = await loop.run_in_executor(None, self.client.getGpsData)

        return altitude_agl, gps_data.gnss.geo_point

    async def get_altitude(self) -> float:
        alt, _ = await self.get_position_data()
        return float(alt)

    async def get_camera_image(self, camera_name="front_center"):
        loop = asyncio.get_event_loop()
        async with self._client_lock:
            responses = await loop.run_in_executor(None, lambda: self.client.simGetImages([
                airsim.ImageRequest(camera_name, airsim.ImageType.Scene, False, False)
            ]))

        if not responses or responses[0].height == 0 or responses[0].width == 0:
            return None

        img_resp = responses[0]
        img1d = np.frombuffer(img_resp.image_data_uint8, dtype=np.uint8)
        try:
            img_bgr = img1d.reshape(img_resp.height, img_resp.width, 3)
        except ValueError as e:
            print(f"[DroneController] Error reshaping image: {e}")
            return None
        return img_bgr

    # --- Команди керування ---

    async def arm_and_takeoff(self, altitude_m: float):
        print(f"[DroneController] Arming and taking off to {altitude_m:.1f}m...")
        loop = asyncio.get_event_loop()
        async with self._client_lock:
            await loop.run_in_executor(None, self.client.armDisarm, True)
            await loop.run_in_executor(None, lambda: self.client.takeoffAsync().join())

            target_z_airsim = self.start_z - altitude_m
            print(f"[DroneController] Moving to AirSim Z={target_z_airsim:.2f}...")
            await loop.run_in_executor(None, lambda: self.client.moveToZAsync(target_z_airsim, 2.0).join())

        print("[DroneController] Takeoff complete at target altitude.")

    async def land(self):
        print("[DroneController] Landing...")
        loop = asyncio.get_event_loop()
        async with self._client_lock:
            await loop.run_in_executor(None, lambda: self.client.landAsync().join())
            print("[DroneController] Landed.")
            await loop.run_in_executor(None, self.client.armDisarm, False)

    async def start_offboard(self):
        async with self._client_lock:
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, self.client.enableApiControl, True)
        print("[DroneController] Ready for velocity commands (API control enabled).")

    async def stop_offboard(self):
        print("[DroneController] Stopping (hovering)...")
        loop = asyncio.get_event_loop()
        async with self._client_lock:
            await loop.run_in_executor(None, lambda: self.client.hoverAsync().join())

    async def set_velocity_body(self, vx: float, vy: float, vz: float, yaw_rate: float = 0.0):
        duration = 0.25
        loop = asyncio.get_event_loop()
        async with self._client_lock:
            self.client.moveByVelocityBodyFrameAsync(
                vx, vy, vz,
                duration,
                drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
                yaw_mode=airsim.YawMode(is_rate=True, yaw_or_rate=yaw_rate)
            )