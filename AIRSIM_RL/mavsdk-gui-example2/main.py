# main.py
import asyncio
import time
import webbrowser
from tkinter import *

from async_tkinter_loop import async_handler, async_mainloop
from drone_controller import DroneController
from rl_avoider import RLAvoider

# ------------------ Глобальні об'єкти ------------------

controller = DroneController()

#MODEL_PATH = "/home/Mike/rl_models/ppo_airsim_last.zip"  # приклад
#MODEL_PATH = "/home/Mike/mavsdk-gui-example2/ppo_checkpoints/ppo_airsim_65000_steps.zip"
MODEL_PATH = "/home/Mike/mavsdk-gui-example2/ppo_checkpoints/ppo_airsim_65000_steps.zip"
rl_avoider = RLAvoider(num_rays=32, model_path=MODEL_PATH)


lastPacketTime = time.time() - 10
auto_rl_running = False  # прапорець для циклу Auto-RL


def hyperLink(url):
    webbrowser.open_new(url)


# ------------------ ТЕЛЕМЕТРІЯ / СТАН ------------------

async def setup():
    """
    Підключення до дрона + запуск потоків телеметрії.
    """
    await controller.connect(portIn.get())

    printPxh("Waiting for drone to connect...")
    asyncio.ensure_future(checkTelem())
    asyncio.ensure_future(print_health())
    asyncio.ensure_future(print_position())


async def checkTelem():
    """
    Періодично перевіряємо, чи приходить телеметрія,
    і змінюємо індикатор LINK (зелений/червоний).
    """
    global lastPacketTime
    while True:
        if (time.time() - lastPacketTime) > 1:
            linkTextObj.config(fg="red")
        else:
            linkTextObj.config(fg="green")
        await asyncio.sleep(1.0)


async def print_health():
    """
    Читаємо health з MAVSDK і підсвічуємо NAV / AHRS / READY.
    """
    global lastPacketTime
    async for health in controller.drone.telemetry.health():
        if (
            health.is_local_position_ok
            and health.is_global_position_ok
            and health.is_home_position_ok
        ):
            posTextObj.config(fg="green")

        if (
            health.is_gyrometer_calibration_ok
            and health.is_accelerometer_calibration_ok
            and health.is_magnetometer_calibration_ok
        ):
            ahrsTextObj.config(fg="green")

        if health.is_armable:
            armTextObj.config(fg="green")

        lastPacketTime = time.time()


async def print_position():
    """
    Виводимо висоту в текстовому полі Altitude AGL.
    """
    global lastPacketTime
    async for position in controller.drone.telemetry.position():
        altText.delete(1.0, "end")
        altText.insert(
            1.0,
            f"{round(position.relative_altitude_m, 1)} for {altIn.get()} m",
        )
        lastPacketTime = time.time()


# ------------------ ПРОСТІ КОМАНДИ ------------------

async def takeoff():
    printPxh("-- Takeoff requested")
    await controller.arm_and_takeoff(float(altIn.get()))


async def land():
    printPxh("-- Landing requested")
    altIn.delete(0, END)
    altIn.insert(0, "0")
    await controller.land()


# ------------------ AUTO-RL ЦИКЛ ------------------

async def auto_rl_loop():
    global auto_rl_running
    auto_rl_running = True

    printPxh("[Auto-RL] Starting auto flight with RL avoidance...")
    await controller.start_offboard()

    try:
        while auto_rl_running:

            vx_des = 2.0
            vy_des = 0.0

            lidar = rl_avoider.fake_lidar()

            z = await controller.get_altitude()
            remaining_x = 100.0

            dvx, dvy = rl_avoider.get_action(lidar, z, remaining_x)

            vx_cmd = vx_des + dvx
            vy_cmd = vy_des + dvy

            printPxh(
                f"[Auto-RL] vx={vx_cmd:.2f}, vy={vy_cmd:.2f} "
                f"(corr: {dvx:.2f}, {dvy:.2f})"
            )

            await controller.set_velocity_body(vx_cmd, vy_cmd, 0.0, yaw_rate=0.0)
            await asyncio.sleep(0.2)

    finally:
        printPxh("[Auto-RL] Stopping...")
        await controller.stop_offboard()


async def stop_auto_rl():
    global auto_rl_running
    auto_rl_running = False
    await controller.stop_offboard()


# ------------------ GUI ------------------

root = Tk()
root.geometry("700x550")
root.title("PX4 MAVSDK GUI Example (with RL stub)")

labelPortText = StringVar()
labelPortText.set("Receiving Port: ")
portLabelObj = Label(root, textvariable=labelPortText, height=4)
portLabelObj.grid(row=1, column=1, rowspan=1, columnspan=1)

defPort = StringVar(root, value="14540")
portIn = Entry(root, textvariable=defPort)
portIn.grid(row=1, column=2, rowspan=1, columnspan=1)

Button(
    root,
    text="Connect",
    command=lambda: async_handler(setup)()
).grid(row=1, column=2, rowspan=2)


posTextStr = StringVar()
posTextStr.set("NAV")
posTextObj = Label(root, textvariable=posTextStr, height=1)
posTextObj.grid(row=2, column=1, rowspan=1, columnspan=1)
posTextObj.config(fg="red")

ahrsTextStr = StringVar()
ahrsTextStr.set("AHRS")
ahrsTextObj = Label(root, textvariable=ahrsTextStr, height=1)
ahrsTextObj.grid(row=2, column=2, rowspan=1, columnspan=1)
ahrsTextObj.config(fg="red")

linkTextStr = StringVar()
linkTextStr.set("LINK")
linkTextObj = Label(root, textvariable=linkTextStr, height=1)
linkTextObj.grid(row=3, column=1, rowspan=1, columnspan=1)
linkTextObj.config(fg="red")

armTextStr = StringVar()
armTextStr.set("READY")
armTextObj = Label(root, textvariable=armTextStr, height=1)
armTextObj.grid(row=3, column=2, rowspan=1, columnspan=1)
armTextObj.config(fg="red")

labelAltInText = StringVar()
labelAltInText.set("Desired Altitude: ")
labelAltInObj = Label(root, textvariable=labelAltInText, height=4)
labelAltInObj.grid(row=2, column=3, rowspan=1, columnspan=1)

defAlt = StringVar(root, value="5")
altIn = Entry(root, textvariable=defAlt)
altIn.grid(row=2, column=4, rowspan=1, columnspan=1)

Button(
    root,
    text="Take-Off",
    command=lambda: async_handler(takeoff)(),
    width=30,
).grid(row=3, column=3, rowspan=1, columnspan=2)

Button(
    root,
    text="Land Current Position",
    command=lambda: async_handler(land)(),
    width=30,
).grid(row=8, column=3, columnspan=2)

# --- Кнопки Auto-RL ---
Button(
    root,
    text="Start Auto-RL",
    command=lambda: async_handler(auto_rl_loop)(),
    width=30,
).grid(row=4, column=3, columnspan=2)

Button(
    root,
    text="Stop Auto-RL",
    command=lambda: async_handler(stop_auto_rl)(),
    width=30,
).grid(row=5, column=3, columnspan=2)

labelAltText = StringVar()
labelAltText.set("Altitude AGL ")
altLabel = Label(root, textvariable=labelAltText, height=4)
altLabel.grid(row=8, column=1, rowspan=1)

altText = Text(root, height=2, width=30)
altText.grid(row=8, column=2, rowspan=1)
altText.insert(END, "0 for 0 m")

pxhOut = Text(root, height=20, width=100)
pxhOut.grid(row=12, column=1, columnspan=4)
pxhOut.insert(END, "Drone state will be shown here...\n")


def printPxh(msg=""):
    pxhOut.insert(END, msg + "\n")
    print(msg)
    pxhOut.see("end")


linkFooter = StringVar()
linkFooter.set("Alireza Ghaderi + Mike — MAVSDK GUI with RL stub")

footerLink = Label(root, fg="green", cursor="hand2", textvariable=linkFooter)
footerLink.bind(
    "<Button-1>",
    lambda e: hyperLink("https://github.com/alireza787b/mavsdk-gui-example"),
)
footerLink.grid(row=17, column=0, columnspan=20)

async_mainloop(root)
