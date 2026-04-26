import isaaclab.sim as sim_utils
from isaaclab.utils import configclass
from isaaclab_tasks.manager_based.manipulation.lift.lift_env_cfg import LiftEnvCfg
import isaaclab.envs.mdp as mdp
from isaaclab.assets import RigidObjectCfg
from isaaclab.sim.spawners.from_files import CuboidCfg

# 导入咱们拼装好的身体
from .go2_z1_asset import GO2_Z1_CFG


@configclass
class Go2Z1LiftEnvCfg(LiftEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        # ==========================================
        # 1. 载入肉身并【终极锁死】底盘
        # ==========================================
        self.scene.robot = GO2_Z1_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

        # 把狗肚子死死焊在离地 0.4 米的半空中，绝不会摔倒！
        self.scene.robot.spawn.articulation_props.fix_root_link = True
        self.scene.robot.init_state.pos = (0.0, 0.0, 0.4)

        # ==========================================
        # 2. 定义“眼睛”：手在哪？目标在哪？
        # ==========================================
        # 告诉框架：计算距离时，测量 Z1 最末端的连杆
        self.scene.ee_frame.parent_prim_path = "{ENV_REGEX_NS}/Robot/link06"

        # 在狗前方刷出一个用来抓的红色小方块
        self.scene.object = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Object",
            spawn=CuboidCfg(
                size=(0.04, 0.04, 0.04),  # 4厘米的方块
                rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                mass_props=sim_utils.MassPropertiesCfg(mass=0.05),  # 50克
                collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0)),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.4, 0.0, 0.02)),  # 放在手前面的地上
        )

        # ==========================================
        # 3. 动作神经元改造：切断腿部，激活手臂
        # ==========================================
        self.actions.joint_pos = None  # 彻底切断原来 12 条狗腿的控制信号

        # 激活手臂的 6 个关节
        self.actions.arm_action = mdp.JointPositionActionCfg(
            asset_name="robot",
            joint_names=["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"],
            scale=0.1,
            use_default_offset=True,
        )

        # 激活夹爪
        # ⚠️ 注意：这里的 joint_names 必须改成你 USD 模型里真实的夹爪关节名字！
        self.actions.gripper_action = mdp.BinaryJointPositionActionCfg(
            asset_name="robot",
            joint_names=["gripperStator", "gripperRotor"],  # 这里填你的夹爪名称，支持正则如 ".*_gripper"
            open_command_expr={".*": 0.0},
            close_command_expr={".*": 0.5},  # 夹紧的角度，需要根据你的模型微调
        )