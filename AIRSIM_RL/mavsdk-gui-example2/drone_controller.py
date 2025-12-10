# drone_controller.py
import asyncio
from mavsdk import System
from mavsdk.offboard import (
    OffboardError,
    VelocityBodyYawspeed,
)


class DroneController:
    """
    Обгортка над MAVSDK:
    - підключення
    - arm / takeoff / land
    - Offboard + швидкість у body-frame (vx, vy, vz)
    """

    def __init__(self):
        self.drone = System()
        self._offboard_started = False

    async def connect(self, port: str):
        await self.drone.connect(system_address=f"udp://:{port}")
        print("[DroneController] Waiting for drone to connect...")

        async for state in self.drone.core.connection_state():
            if state.is_connected:
                print("[DroneController] Connected!")
                break

        print("[DroneController] Waiting for global position / health...")
        async for health in self.drone.telemetry.health():
            # мінімальна перевірка
            if (
                health.is_global_position_ok
                and health.is_home_position_ok
                and health.is_gyrometer_calibration_ok
            ):
                print("[DroneController] Health OK")
                break

    async def arm_and_takeoff(self, altitude_m: float):
        print("[DroneController] Arming...")
        await self.drone.action.arm()

        print(f"[DroneController] Takeoff to {altitude_m} m...")
        await self.drone.action.set_takeoff_altitude(altitude_m)
        await self.drone.action.takeoff()

    async def land(self):
        print("[DroneController] Landing...")
        await self.drone.action.land()

    async def get_altitude(self) -> float:
        async for pos in self.drone.telemetry.position():
            return pos.relative_altitude_m

    async def start_offboard(self):
        """
        Запускаємо offboard-режим зі нульовою швидкістю.
        """
        if self._offboard_started:
            return

        print("[DroneController] Starting offboard...")
        # початкове значення обов'язкове
        await self.drone.offboard.set_velocity_body(
            VelocityBodyYawspeed(0.0, 0.0, 0.0, 0.0)
        )

        try:
            await self.drone.offboard.start()
            self._offboard_started = True
            print("[DroneController] Offboard started")
        except OffboardError as e:
            print(f"[DroneController] Offboard start failed: {e}")
            self._offboard_started = False

    async def stop_offboard(self):
        if not self._offboard_started:
            return
        try:
            await self.drone.offboard.stop()
            print("[DroneController] Offboard stopped")
        except OffboardError as e:
            print(f"[DroneController] Offboard stop failed: {e}")
        finally:
            self._offboard_started = False

    async def set_velocity_body(self, vx: float, vy: float, vz: float, yaw_rate: float = 0.0):
        """
        Встановити швидкість у body-frame (м/с).
        Викликається з нашого Auto-RL-циклу.
        """
        if not self._offboard_started:
            await self.start_offboard()

        cmd = VelocityBodyYawspeed(vx, vy, vz, yaw_rate)
        await self.drone.offboard.set_velocity_body(cmd)
