# main.py
import asyncio
import time
import webbrowser
from tkinter import *
import os
import subprocess
import numpy as np

from async_tkinter_loop import async_handler, async_mainloop
from drone_controller import DroneController
from rl_avoider import RLAvoider
import airsim

try:
    from AIRSIM_RL.yolo_depth_rays import YoloDepthRays

    print("[Main] YoloDepthRays imported successfully.")
except ImportError as e:
    print(f"[Error] Could not import YoloDepthRays: {e}")
    exit(1)

# ------------------ Глобальні об'єкти ------------------
controller = DroneController()
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "ppo_checkpoints", "ppo_airsim_115000_steps")

rl_avoider = RLAvoider(num_rays=32, model_path=MODEL_PATH)

print("[Main] Initializing YoloDepthRays (loading YOLO and MiDaS models)...")
yolo_depth_processor = YoloDepthRays()
print("[Main] YoloDepthRays initialized.")

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DB_DIR = os.path.dirname(CURRENT_DIR)
DB_PATH = os.path.join(DB_DIR, "drone_training.db")

auto_rl_running = False


# --- Helper Functions ---
def open_db_viewer():
    if os.path.exists(DB_PATH):
        try:
            if os.name == 'nt':
                os.startfile(DB_PATH)
            elif os.name == 'posix':
                subprocess.call(('xdg-open', DB_PATH))
        except Exception as e:
            printPxh(f"[Error] Could not open DB file: {e}")
    else:
        printPxh(f"[Error] Database file not found.")


def hyperLink(url): webbrowser.open_new(url)


# --- Перетворення швидкостей ---
def get_body_frame_velocities(state):

    # Глобальні швидкості
    v_world_x = state.kinematics_estimated.linear_velocity.x_val  # North
    v_world_y = state.kinematics_estimated.linear_velocity.y_val  # East

    # Отримуємо кут повороту (Yaw) в радіанах
    orientation_quat = state.kinematics_estimated.orientation
    pitch, roll, yaw = airsim.to_eularian_angles(orientation_quat)

    body_vx = v_world_x * np.cos(yaw) + v_world_y * np.sin(yaw)
    body_vy = -v_world_x * np.sin(yaw) + v_world_y * np.cos(yaw)

    return body_vx, body_vy


# ------------------ ТЕЛЕМЕТРІЯ ------------------
async def setup():
    printPxh("Connecting to AirSim...")
    try:
        await controller.connect()
    except Exception as e:
        printPxh(f"Connection ERROR: {e}"); return
    printPxh("Connected! Starting polling...")
    asyncio.ensure_future(checkTelem())
    asyncio.ensure_future(print_health_poll())
    asyncio.ensure_future(print_position_poll())


async def checkTelem():
    while True:
        linkTextObj.config(fg="green" if controller.is_connected() else "red")
        await asyncio.sleep(1.0)


async def print_health_poll():
    while True:
        if controller.is_connected():
            posTextObj.config(fg="green")
            try:
                gps = controller.client.getGpsData()
                ahrsTextObj.config(fg="green" if gps and gps.gnss.geo_point.altitude != 0 else "red")
                state = await controller.get_multirotor_state()
                armTextObj.config(fg="red",
                                  text="DISARMED") if state.landed_state == airsim.LandedState.Landed else armTextObj.config(
                    fg="green", text="ARMED")
            except Exception:
                ahrsTextObj.config(fg="red"); armTextObj.config(fg="red")
        else:
            posTextObj.config(fg="red"); ahrsTextObj.config(fg="red"); armTextObj.config(fg="red")
        await asyncio.sleep(0.5)


async def print_position_poll():
    while True:
        if controller.is_connected():
            try:
                altitude, _ = await controller.get_position_data()
                altText.delete(1.0, "end");
                altText.insert(1.0, f"{round(altitude, 1)} m AGL")
            except Exception as e:
                pass
        await asyncio.sleep(0.2)


# ------------------ КОМАНДИ ------------------
async def takeoff():
    printPxh("-- Takeoff requested")
    try:
        target_alt = float(takeoffAltVar.get())
        if target_alt <= 0.5: target_alt = 1.0; takeoffAltVar.set("1.0")
        printPxh(f"Target altitude: {target_alt} m")
        await controller.arm_and_takeoff(target_alt)
    except ValueError:
        printPxh("[Error] Invalid altitude format.")


async def land(): printPxh("-- Landing requested"); await controller.land()


async def reset_world():
    printPxh("--- RESETTING WORLD ---")
    global auto_rl_running
    if auto_rl_running: await stop_auto_rl(); await asyncio.sleep(0.5)
    try:
        await controller.reset_simulator(); printPxh("World reset complete.")
    except Exception as e:
        printPxh(f"[Error] Reset failed: {e}")


# ------------------ AUTO-RL ЦИКЛ (ПРАВИЛЬНІ ШВИДКОСТІ) ------------------
async def auto_rl_loop():
    global auto_rl_running
    if not controller.is_connected(): printPxh("[Error] Not connected."); return
    auto_rl_running = True
    printPxh("[Auto-RL] Starting (Vision-based)...")
    await controller.start_offboard()

    TARGET_X_DIST = 30.0
    start_pos_x = None
    log_counter = 0

    try:
        while auto_rl_running and controller.is_connected():
            try:
                state = await controller.get_multirotor_state()
                z_raw = state.kinematics_estimated.position.z_val
                z_agl = controller.start_z - z_raw

                # --- ВАЖЛИВО: Отримуємо правильні швидкості в Body Frame ---
                body_vx, body_vy = get_body_frame_velocities(state)

                current_pos_x = state.kinematics_estimated.position.x_val
                if start_pos_x is None: start_pos_x = current_pos_x
                remaining_x = TARGET_X_DIST - (current_pos_x - start_pos_x)

                frame_bgr = await controller.get_camera_image(camera_name="front_center")
                if frame_bgr is None: await asyncio.sleep(0.05); continue

                try:
                    rays, _, _ = yolo_depth_processor.compute_rays(frame_bgr)
                    pseudo_lidar = rays
                    min_dist = np.min(pseudo_lidar)
                except IndexError:
                    await asyncio.sleep(0.05); continue
                except Exception as e:
                    printPxh(f"[Vision Error]: {e}"); await asyncio.sleep(0.05); continue

            except Exception as e:
                printPxh(f"[State Error]: {e}"); await asyncio.sleep(0.05); continue

            # --- Агент приймає рішення на основі ПРАВИЛЬНИХ даних ---
            dvx, dvy = rl_avoider.get_action(pseudo_lidar, remaining_x, body_vx, body_vy)

            vx_cmd = float(np.clip(dvx, -1.0, 1.0))
            vy_cmd = float(np.clip(dvy, -1.0, 1.0))

            try:
                target_hold_alt = float(takeoffAltVar.get())
            except:
                target_hold_alt = 3.0
            vz_cmd = -float(np.clip(target_hold_alt - z_agl, -0.5, 0.5))

            log_counter += 1
            if log_counter % 5 == 0:
                # Логуємо реальну швидкість вперед (body_vx) і команду агента
                printPxh(f"[DBG] Dist:{min_dist:.1f}m | Speed:{body_vx:.1f}m/s | Cmd: vx={vx_cmd:.2f}, vy={vy_cmd:.2f}")

            await controller.set_velocity_body(vx_cmd, vy_cmd, vz_cmd, yaw_rate=0.0)
            await asyncio.sleep(0.2)

    except Exception as e:
        printPxh(f"[Auto-RL] Critical error: {e}")
    finally:
        printPxh("[Auto-RL] Stopping...")
        auto_rl_running = False
        await controller.stop_offboard()


async def stop_auto_rl(): global auto_rl_running; auto_rl_running = False


# ------------------ GUI LAYOUT ------------------
root = Tk();
root.geometry("700x700");
root.title("AirSim Vision-Based RL-Agent GUI")
Button(root, text="RESET WORLD", command=lambda: async_handler(reset_world)(), height=2, width=20, bg="#ffcccc",
       font=("Arial", 10, "bold")).grid(row=0, column=1, rowspan=1, columnspan=2, pady=(10, 0))
Button(root, text="Connect to AirSim", command=lambda: async_handler(setup)(), height=2, width=20, bg="#dddddd").grid(
    row=1, column=1, rowspan=1, columnspan=2, pady=10)
posTextStr = StringVar();
posTextStr.set("NAV (Conn)");
posTextObj = Label(root, textvariable=posTextStr, height=1);
posTextObj.grid(row=2, column=1, rowspan=1, columnspan=1);
posTextObj.config(fg="red")
ahrsTextStr = StringVar();
ahrsTextStr.set("Video OK");
ahrsTextObj = Label(root, textvariable=ahrsTextStr, height=1);
ahrsTextObj.grid(row=2, column=2, rowspan=1, columnspan=1);
ahrsTextObj.config(fg="red")
Label(root, text="Takeoff Alt:", height=1).grid(row=2, column=3, rowspan=1, columnspan=1, sticky="e")
takeoffAltVar = StringVar(value="3.0");
Entry(root, textvariable=takeoffAltVar, width=10).grid(row=2, column=4, rowspan=1, columnspan=1, sticky="w")
linkTextStr = StringVar();
linkTextStr.set("LINK");
linkTextObj = Label(root, textvariable=linkTextStr, height=1);
linkTextObj.grid(row=3, column=1, rowspan=1, columnspan=1);
linkTextObj.config(fg="red")
armTextStr = StringVar();
armTextStr.set("DISARMED");
armTextObj = Label(root, textvariable=armTextStr, height=1);
armTextObj.grid(row=3, column=2, rowspan=1, columnspan=1);
armTextObj.config(fg="red")
Button(root, text="Take-Off", command=lambda: async_handler(takeoff)(), width=30).grid(row=3, column=3, rowspan=1,
                                                                                       columnspan=2)
Button(root, text="Land", command=lambda: async_handler(land)(), width=30).grid(row=8, column=3, columnspan=2)
Button(root, text="Start Auto-RL (Vision Based)", command=lambda: async_handler(auto_rl_loop)(), width=30,
       bg="#aaffaa").grid(row=4, column=3, columnspan=2)
Button(root, text="Stop Auto-RL", command=lambda: async_handler(stop_auto_rl)(), width=30, bg="#ffaaaa").grid(row=5,
                                                                                                              column=3,
                                                                                                              columnspan=2)
Button(root, text="OPEN DATABASE VIEWER", command=open_db_viewer, width=30, bg="#e1e1e1",
       font=("Arial", 10, "bold")).grid(row=9, column=3, columnspan=2, pady=10)
labelAltText = StringVar();
labelAltText.set("Altitude AGL ");
altLabel = Label(root, textvariable=labelAltText, height=4);
altLabel.grid(row=8, column=1, rowspan=1)
altText = Text(root, height=2, width=30);
altText.grid(row=8, column=2, rowspan=1);
altText.insert(END, "Not connected")
pxhOut = Text(root, height=25, width=100);
pxhOut.grid(row=12, column=1, columnspan=4);
pxhOut.insert(END, "Ready. Enter desired altitude and Take-Off.\n")


def printPxh(msg=""): pxhOut.insert(END, msg + "\n"); print(msg); pxhOut.see("end")


linkFooter = StringVar();
linkFooter.set("AirSim Direct GUI with Vision-Based PPO Agent");
footerLink = Label(root, fg="green", cursor="hand2", textvariable=linkFooter);
footerLink.grid(row=17, column=0, columnspan=20)
async_mainloop(root)