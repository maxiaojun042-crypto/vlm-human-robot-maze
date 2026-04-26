import safe

import argparse
import sys
import os
import time
import math
import random
import torch
import numpy as np
from PIL import Image, ImageDraw
import zmq

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(parent_dir)

import cli_args
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="G1 Hierarchical Navigation")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--task", type=str, default="Isaac-G1-AirGround-v0")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

args_cli.enable_cameras = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import isaaclab.sim as sim_utils
from rsl_rl.runners import OnPolicyRunner
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config
import importlib.metadata as metadata


# ==========================================
# 🎲 终极深渊迷宫引擎
# ==========================================
def generate_random_maze(size=10):
    maze = [[1 for _ in range(size)] for _ in range(size)]

    for i in range(1, 3):
        for j in range(1, 3):
            maze[i][j] = 0

    stack = [(2, 2)]
    visited = set([(1, 1), (1, 2), (2, 1), (2, 2)])

    while stack:
        x, y = stack[-1]
        neighbors = []
        for dx, dy in [(0, 2), (0, -2), (2, 0), (-2, 0)]:
            nx, ny = x + dx, y + dy
            if 1 <= nx < size - 1 and 1 <= ny < size - 1 and (nx, ny) not in visited:
                neighbors.append((nx, ny, dx, dy))

        if neighbors:
            nx, ny, dx, dy = random.choice(neighbors)
            maze[x + dx // 2][y + dy // 2] = 0
            maze[nx][ny] = 0
            visited.add((nx, ny))
            stack.append((nx, ny))
        else:
            stack.pop()

    for _ in range(8):
        rx, ry = random.randint(1, size - 2), random.randint(1, size - 2)
        maze[rx][ry] = 0

    zeros = [(i, j) for i in range(size) for j in range(size) if maze[i][j] == 0 and (i + j) > 10]
    if not zeros:
        zeros = [(8, 8)]
        maze[8][8] = 0

    tx, ty = random.choice(zeros)
    maze[tx][ty] = 2

    return maze, tx, ty


GLOBAL_MAZE, TARGET_X_IDX, TARGET_Y_IDX = generate_random_maze()
TARGET_PHYS_X = TARGET_X_IDX * 3.0 + 1.5 - 4.5
TARGET_PHYS_Y = TARGET_Y_IDX * 3.0 + 1.5 - 4.5
print("🎲 [无限迷宫引擎] 随机地图已生成，安全广场已清空，准备发车！")


def save_camera_image(cam_sensor, filename):
    if hasattr(cam_sensor.data, "output_images"):
        img_tensor = cam_sensor.data.output_images["rgb"][0]
    else:
        img_tensor = cam_sensor.data.output["rgb"][0]

    img_np = img_tensor.cpu().numpy()[:, :, :3]
    if img_np.dtype != np.uint8:
        img_np = (img_np * 255).astype(np.uint8) if img_np.max() <= 1.0 else img_np.astype(np.uint8)

    temp_name = f"temp_{filename}"
    Image.fromarray(img_np).save(temp_name)
    os.replace(temp_name, filename)


def generate_2d_minimap(pos_x, pos_y, filename="uav_frame.jpg"):
    try:
        img_size = 800
        scale = img_size / 30.0
        img = Image.new('RGB', (img_size, img_size), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        GRID_SIZE = 3.0

        for i in range(10):
            for j in range(10):
                x1 = i * GRID_SIZE * scale
                y1 = j * GRID_SIZE * scale
                x2 = (i + 1) * GRID_SIZE * scale
                y2 = (j + 1) * GRID_SIZE * scale
                if GLOBAL_MAZE[i][j] == 1:
                    draw.rectangle([x1, y1, x2, y2], fill=(0, 0, 0))
                elif GLOBAL_MAZE[i][j] == 2:
                    draw.ellipse([x1, y1, x2, y2], fill=(255, 0, 0))

        cx = (pos_x + 4.5) * scale
        cy = (pos_y + 4.5) * scale
        draw.ellipse([(cx - 20, cy - 20), (cx + 20, cy + 20)], fill=(0, 255, 255))

        img.save(filename)
    except Exception as e:
        pass


def setup_god_mode_scene():
    import omni.usd
    stage = omni.usd.get_context().get_stage()

    # ✅ 只在第一次创建灯光
    if not stage.GetPrimAtPath("/World/DomeLight").IsValid():
        light_cfg = sim_utils.DomeLightCfg(intensity=1500.0, color=(1.0, 1.0, 1.0))
        sim_utils.spawn_light("/World/DomeLight", light_cfg)

    # ✅ 确保容器存在
    if not stage.GetPrimAtPath("/World/Walls").IsValid():
        stage.DefinePrim("/World/Walls", "Xform")

    GRID_SIZE = 3.0

    wall_cfg = sim_utils.CuboidCfg(
        size=(GRID_SIZE, GRID_SIZE, 3.0),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.5, 0.5, 0.5)),
        physics_material=sim_utils.RigidBodyMaterialCfg(),
        collision_props=sim_utils.CollisionPropertiesCfg()
    )

    target_cfg = sim_utils.SphereCfg(
        radius=0.8,
        visual_material=sim_utils.PreviewSurfaceCfg(
            diffuse_color=(1.0, 0.0, 0.0),
            emissive_color=(1.0, 0.0, 0.0)
        ),
    )

    # 🔥 生成墙体
    for i in range(10):
        for j in range(10):
            x = i * GRID_SIZE + (GRID_SIZE / 2.0) - 4.5
            y = j * GRID_SIZE + (GRID_SIZE / 2.0) - 4.5
            z = 1.5 if GLOBAL_MAZE[i][j] == 1 else -10.0

            sim_utils.spawn_cuboid(
                f"/World/Walls/Wall_{i}_{j}",
                wall_cfg,
                translation=(x, y, z)
            )

    # 🔥 目标点
    sim_utils.spawn_sphere(
        "/World/RedCore",
        target_cfg,
        translation=(TARGET_PHYS_X, TARGET_PHYS_Y, 0.8)
    )


def rebuild_maze_scene():
    import omni.usd
    stage = omni.usd.get_context().get_stage()

    # 🔥 1. 删除旧墙
    for i in range(10):
        for j in range(10):
            prim_path = f"/World/Walls/Wall_{i}_{j}"
            prim = stage.GetPrimAtPath(prim_path)
            if prim.IsValid():
                stage.RemovePrim(prim_path)

    # 🔥 2. 删除目标球
    target_prim = stage.GetPrimAtPath("/World/RedCore")
    if target_prim.IsValid():
        stage.RemovePrim("/World/RedCore")

    # 🔥 3. 重新生成
    setup_god_mode_scene()


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    global GLOBAL_MAZE, TARGET_PHYS_X, TARGET_PHYS_Y

    env = gym.make(args_cli.task, cfg=env_cfg)
    setup_god_mode_scene()

    base_vel_term = env.unwrapped.command_manager.get_term("base_velocity")
    if hasattr(base_vel_term, "compute"):
        base_vel_term.compute = lambda dt: None

    installed_version = metadata.version("rsl-rl-lib")
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)

    env_wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env_wrapped, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)

    agent_cfg.experiment_name = "g1_rough"
    agent_cfg.load_run = "2026-04-17_15-03-45"
    agent_cfg.load_checkpoint = "model_2750.pt"

    log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=env_wrapped.unwrapped.device)

    obs = env_wrapped.get_observations()

    context = zmq.Context()
    subscriber = context.socket(zmq.SUB)
    subscriber.setsockopt(zmq.CONFLATE, 1)
    subscriber.connect("tcp://127.0.0.1:5556")
    subscriber.setsockopt_string(zmq.SUBSCRIBE, "")

    # 🔥 修复运镜系统：直接调用最底层的纯血 USD API，彻底抛弃淘汰的 omni.isaac.core！
    try:
        import omni.usd
        from pxr import UsdGeom, Gf
        stage = omni.usd.get_context().get_stage()
        cam_prim = stage.GetPrimAtPath("/World/Global_UAV_Camera")
        if cam_prim.IsValid():
            xform = UsdGeom.XformCommonAPI(cam_prim)
            xform.SetTranslate((10.5, 10.5, 38.0))
            print("🎥 [运镜组] 底层 USD API 摄像机接管成功！")
    except Exception:
        pass

    timestep = 0
    waiting_for_vlm = False
    vlm_cooldown = 0
    level_start_lock = 0  # 🔥 关键：新关卡初始冷却锁

    prev_left_dist = 1.0
    prev_right_dist = 1.0

    active_target_vec = None
    turn_timeout = 0
    current_pos_x = 0.0
    current_pos_y = 0.0

    locked_yaw = 0.0
    last_turn_yaw = 0.0
    turn_lock_frames = 0
    world_positions = []

    print("🚀 [无缝连刷防崩溃版] PyTorch 内存保护罩已开启！")

    while simulation_app.is_running():
        target_vx = 0.0
        target_yaw = 0.0

        try:
            if hasattr(env.unwrapped.scene, "articulations") and "robot" in env.unwrapped.scene.articulations:
                robot_data = env.unwrapped.scene.articulations["robot"].data
                pos = robot_data.root_pos_w[0]
                quat = robot_data.root_quat_w[0]
            elif hasattr(env.unwrapped.scene, "robot"):
                robot_data = env.unwrapped.scene.robot.data
                pos = robot_data.root_pos_w[0]
                quat = robot_data.root_quat_w[0]
            else:
                pos = env.unwrapped.scene.sensors["camera_g1"].data.pos_w[0]
                quat = torch.tensor([1.0, 0.0, 0.0, 0.0])

            current_pos_x = pos[0].item()
            current_pos_y = pos[1].item()

            q = quat.cpu().numpy()
            current_yaw = math.atan2(2.0 * (q[0] * q[3] + q[1] * q[2]), 1.0 - 2.0 * (q[2] * q[2] + q[3] * q[3]))
            hx, hy = math.cos(current_yaw), math.sin(current_yaw)

            world_positions.append(pos.cpu().numpy().copy())
            if len(world_positions) > 50: world_positions.pop(0)

        except Exception:
            hx, hy = 1.0, 0.0

        dist_to_target = math.hypot(current_pos_x - TARGET_PHYS_X, current_pos_y - TARGET_PHYS_Y)
        if dist_to_target < 1.2:
            print("\n" + "🎉" * 15)
            print("🎉 恭喜！机器人成功到达终点，通关完成！")
            print("🎉" * 15 + "\n")

            cmd_buffer = env.unwrapped.command_manager.get_command("base_velocity")
            cmd_buffer[:, 0] = 0.0
            cmd_buffer[:, 1] = 0.0
            cmd_buffer[:, 2] = 0.0
            with torch.inference_mode():
                actions = policy(obs)
                env_wrapped.step(actions)

            ans = input("❓ 游戏通关！是否生成新迷宫开始下一关？(y/n): ")
            if ans.lower() == 'y':
                print("🔄 正在施展地形魔术，重构物理世界...")
                GLOBAL_MAZE, TARGET_X_IDX, TARGET_Y_IDX = generate_random_maze()
                TARGET_PHYS_X = TARGET_X_IDX * 3.0 + 1.5 - 4.5
                TARGET_PHYS_Y = TARGET_Y_IDX * 3.0 + 1.5 - 4.5

                rebuild_maze_scene()

                simulation_app.update()

                print("🔄 迷宫重构完毕，正在安全重置机器人坐标...")

                # 🔥 致命修复：加上 inference_mode 保护套，防止 GPU 内存冲突导致闪退！
                with torch.inference_mode():
                    reset_res = env_wrapped.reset()
                    obs = reset_res[0] if isinstance(reset_res, tuple) else reset_res

                timestep = 0
                vlm_cooldown = 0
                waiting_for_vlm = False
                active_target_vec = None
                locked_yaw = 0.0
                last_turn_yaw = 0.0
                turn_lock_frames = 0
                world_positions.clear()

                print("🚀 新关卡开始！全速狂飙！")
                continue
            else:
                print("👋 演示结束，成功通关！完美落幕。")
                break

        if not waiting_for_vlm:
            try:
                while True: subscriber.recv_json(flags=zmq.NOBLOCK)
            except zmq.Again:
                pass

        try:
            cam_sensor = env.unwrapped.scene.sensors["camera_g1"]
            if hasattr(cam_sensor.data, "output_images"):
                depth_tensor = cam_sensor.data.output_images["distance_to_image_plane"][0]
            else:
                depth_tensor = cam_sensor.data.output["distance_to_image_plane"][0]

            depth_np = depth_tensor.cpu().numpy().squeeze()
            if depth_np.ndim > 2:
                depth_np = depth_np[:, :, 0]
            depth_np = np.nan_to_num(depth_np, nan=0.0, posinf=10.0, neginf=0.0)
            H, W = depth_np.shape

            roi = depth_np[H // 4: H // 2 - 40, :]

            left_dist = np.percentile(roi[:, :W // 3], 10)
            center_dist = np.percentile(roi[:, W // 3:2 * W // 3], 10)
            right_dist = np.percentile(roi[:, 2 * W // 3:], 10)

            delta_left = left_dist - prev_left_dist
            delta_right = right_dist - prev_right_dist
            prev_left_dist = left_dist
            prev_right_dist = right_dist

            is_front_blocked = center_dist < 1.5
            left_opening = (left_dist > 4.0)
            right_opening = (right_dist > 4.0)
            is_side_open = (left_opening or right_opening) and center_dist > 1.5

            if vlm_cooldown > 0:
                vlm_cooldown -= 1

            if dist_to_target < 2.8:
                target_angle = math.atan2(TARGET_PHYS_Y - current_pos_y, TARGET_PHYS_X - current_pos_x)
                angle_diff = (target_angle - current_yaw + math.pi) % (2 * math.pi) - math.pi

                target_yaw = np.clip(angle_diff * 3.0, -1.0, 1.0)
                target_vx = 1.7

                active_target_vec = None
                turn_lock_frames = 0
                waiting_for_vlm = False

                if timestep % 25 == 0:
                    print(f"🎯 [末端锁定] 猎物在眼前 (距 {dist_to_target:.1f}m)！全速冲锋撞击！")

            elif waiting_for_vlm:
                target_vx = 0.0
                target_yaw = 0.0

                if timestep % 25 == 0:
                    try:
                        generate_2d_minimap(current_pos_x, current_pos_y)
                    except Exception:
                        pass

                try:
                    msg = subscriber.recv_json(flags=zmq.NOBLOCK)
                    screen_direction = msg.get('global_direction')

                    if screen_direction:
                        print(f"🧠 大脑指令到达：屏幕向量 [{screen_direction.upper()}]")
                        waiting_for_vlm = False
                        vlm_cooldown = 100

                        screen_vec = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}
                        active_target_vec = screen_vec.get(screen_direction)
                        turn_timeout = 100
                except zmq.Again:
                    pass

            elif active_target_vec is not None:
                tx, ty = active_target_vec
                dot = hx * tx + hy * ty
                cross = hx * ty - hy * tx

                if dot > 0.98 or turn_timeout <= 0:
                    active_target_vec = None
                    target_vx = 1.7
                    target_yaw = 0.0
                else:
                    target_yaw = np.clip(cross * 3.0, -1.0, 1.0)
                    target_vx = 0.25
                    turn_timeout -= 1

            elif turn_lock_frames > 0:
                target_vx = 0.1
                target_yaw = locked_yaw
                turn_lock_frames -= 1

            else:
                if vlm_cooldown == 0 and (is_front_blocked or is_side_open):
                    waiting_for_vlm = True
                    print(f"🛑 雷达预警：发现路口，紧急呼叫上帝之眼！")
                    try:
                        generate_2d_minimap(current_pos_x, current_pos_y)
                    except Exception:
                        pass

                elif is_front_blocked or locked_yaw != 0.0:
                    if center_dist > 2.5:
                        locked_yaw = 0.0
                        target_vx = 1.7
                        target_yaw = 0.0
                    else:
                        if locked_yaw == 0.0:
                            locked_yaw = 1.2 if left_dist > right_dist else -1.2

                        turn_lock_frames = 10
                        target_vx = 0.1
                        target_yaw = locked_yaw

                else:
                    locked_yaw = 0.0
                    left_repulsion = 1.0 / (left_dist + 0.6)
                    right_repulsion = 1.0 / (right_dist + 0.6)
                    steer_yaw = right_repulsion - left_repulsion

                    target_vx = 1.7
                    target_yaw = np.clip(steer_yaw * 0.5, -0.4, 0.4)

        except Exception as e:
            print(f"🔥 严重异常: 视觉雷达崩溃 -> {e}")
            target_vx = 0.8
            target_yaw = 0.0

        cmd_buffer = env.unwrapped.command_manager.get_command("base_velocity")
        cmd_buffer[:, 0] = target_vx
        cmd_buffer[:, 1] = 0.0
        cmd_buffer[:, 2] = target_yaw

        with torch.inference_mode():
            actions = policy(obs)
            obs, _, _, _ = env_wrapped.step(actions)

        timestep += 1

    simulation_app.close()


if __name__ == "__main__":
    main()