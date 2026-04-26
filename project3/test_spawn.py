import argparse
from omni.isaac.lab.app import AppLauncher

# 1. 初始化并启动 Omniverse 仿真应用 (这一步必须放在最前面)
parser = argparse.ArgumentParser(description="Spawn the Go2-Z1 combined robot.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# 2. 只有在仿真应用启动后，才能导入 Isaac Lab 的物理模块
import torch
import omni.isaac.lab.sim as sim_utils
from omni.isaac.lab.scene import InteractiveScene, InteractiveSceneCfg
from omni.isaac.lab.assets import AssetBaseCfg
from omni.isaac.lab.utils import configclass

# 导入你刚刚写的机器人配置！
from go2_z1_asset import GO2_Z1_CFG

@configclass
class SceneCfg(InteractiveSceneCfg):
    """配置仿真场景"""
    # 添加物理地板
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg()
    )
    # 添加环境光，让你能看清模型
    dome_light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.8, 0.8, 0.8))
    )
    # 召唤你的机器人！
    robot = GO2_Z1_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

def main():
    # 设置物理引擎的步长
    sim_cfg = sim_utils.SimulationCfg(dt=0.01)
    sim = sim_utils.SimulationContext(sim_cfg)

    # 创建场景 (这里我们先只生成 1 只做测试)
    scene_cfg = SceneCfg(num_envs=1, env_spacing=2.0)
    scene = InteractiveScene(scene_cfg)

    # 重置并开始物理仿真
    sim.reset()
    print("[INFO]: 物理世界已就绪！看看你的机器人站稳了吗？")

    # 保持仿真一直运行，直到你手动关闭窗口
    while simulation_app.is_running():
        # 让物理引擎向前推演一步
        sim.step()
        # 更新场景状态
        scene.update(sim_cfg.dt)

if __name__ == "__main__":
    main()
    simulation_app.close()