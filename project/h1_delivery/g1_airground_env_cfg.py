import os
import torch
from isaaclab.utils import configclass
from isaaclab.sensors import CameraCfg
import isaaclab.sim as sim_utils
from isaaclab.terrains import TerrainImporterCfg, MeshPlaneTerrainCfg # 导入最稳的平地配置

# 继承基础配置
from h1_delivery.g1_run_env_cfg import G1RoughrunEnvCfg

@configclass
class G1AirGroundMazeEnvCfg(G1RoughrunEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        # 彻底关掉课程学习，我们要手动接管
        if hasattr(self, "curriculum") and hasattr(self.curriculum, "terrain_levels"):
            self.curriculum.terrain_levels = None

        self.scene.num_envs = 1
        self.episode_length_s = 600.0

        # 🔥 关键：改回最简单的平地，保证能跑通！
        self.scene.terrain = TerrainImporterCfg(
            prim_path="/World/ground",
            terrain_type="plane",
            collision_group=-1
        )

        # 1. 🤖 修改机器人出生点：对准矩阵迷宫的起点 (网格坐标 1,1)
        self.scene.robot.init_state.pos = (3.0, 3.0, 1.0)  # 世界坐标 X=3, Y=3

        # ==========================================
        # 🔥 双路视觉流架构部署
        # ==========================================

        # --- 📸 视角 A：G1 第一人称双目 (RGB + Depth) ---
        self.scene.camera_g1 = CameraCfg(
            prim_path="{ENV_REGEX_NS}/Robot/torso_link/front_camera",
            update_period=0.10, height=480, width=640,
            # 🔥 核心：增加 "distance_to_image_plane" (深度图矩阵)
            data_types=["rgb", "distance_to_image_plane"],
            spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, clipping_range=(0.1, 100.0)),
            offset=CameraCfg.OffsetCfg(pos=(0.4, 0.0, 0.2), rot=(0.5, -0.5, 0.5, -0.5)),
        )

        # --- 🚁 视角 B：无人机上帝地图相机 (完美还原版) ---
        self.scene.camera_uav = CameraCfg(
            prim_path="/World/Global_UAV_Camera",
            update_period=0.11, height=640, width=640, data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(focal_length=10.0, clipping_range=(0.1, 500.0)),
            # 🔥 恢复你让我记死的参数：25米高空，绝对垂直俯视！
            offset=CameraCfg.OffsetCfg(pos=(10.0, 10.0, 25), rot=(0.0, 0.707, 0.707, 0.0)),
        )

        # 1. 🤖 修正机器人出生点：对准迷宫起点 (3.0, 3.0)
        # 🔥 新增 rot=(0.707, 0.0, 0.0, 0.707)：让机器人绕 Z 轴旋转 90 度，面朝 +Y 轴（也就是走廊的方向），不再面壁思过！
        # (1,1) 网格在 3.0m 体系下的中心坐标是 4.5m
        self.scene.robot.init_state.pos = (4.5, 4.5, 1.0)
        self.scene.robot.init_state.rot = (0.707, 0.0, 0.0, 0.707)  # 面朝走廊不变