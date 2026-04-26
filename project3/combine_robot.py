from isaacsim import SimulationApp
simulation_app = SimulationApp({"headless": True})

import omni.kit.commands
from omni.isaac.core.utils.stage import save_stage, get_current_stage
from omni.isaac.core.utils.prims import define_prim, get_prim_at_path

# 1. 基础路径
GO2_PATH = "E:/robot/project3/go2/go2.usd"
PANDA_URL = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/Isaac/Robots/FrankaEmika/panda_instanceable.usd"
SAVE_PATH = "E:/robot/project3/go2_franka_combined.usd"

# 2. 引用两个机器人
stage = get_current_stage()
dog_prim = define_prim("/World/Robot", "Xform")
dog_prim.GetReferences().AddReference(GO2_PATH)

# 3. 把手臂引用到狗肚子（base）下面，实现物理跟随
arm_path = "/World/Robot/base/Franka"
arm_prim = define_prim(arm_path, "Xform")
arm_prim.GetReferences().AddReference(PANDA_URL)

# 4. 【核心魔法】删除手臂多余的灵魂，防止塌陷
# 我们不删节点，只禁用它的 Articulation 属性
omni.kit.commands.execute("UnapplyArticulationRoot", prim_path=arm_path)

# 5. 调整手臂位置（相对狗肚子的坐标）
from pxr import Gf
arm_prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(0.0, 0.0, 0.15))

# 6. 保存新模型
save_stage(SAVE_PATH)
print(f"🎉 终极机甲已合成！路径: {SAVE_PATH}")
simulation_app.close()