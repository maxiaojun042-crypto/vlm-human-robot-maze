import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

# 直接加载我们用代码刚刚完美融合的那个模型
GO2_Z1_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path="E:/robot/project3/go2_z1_code_combined.usd",
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.4),
        joint_pos={
            # 机器狗站立姿态
            ".*L_hip_joint": 0.1,
            ".*R_hip_joint": -0.1,
            "F[L,R]_thigh_joint": 0.8,
            "R[L,R]_thigh_joint": 1.0,
            ".*_calf_joint": -1.5,
            # 机械臂收缩姿态
            "joint1": 0.0, "joint2": 1.5, "joint3": -1.0,
            "joint4": 0.0, "joint5": 0.0, "joint6": 0.0,
        },
    ),
    actuators={
        "legs": ImplicitActuatorCfg(
            joint_names_expr=["FL_.*", "FR_.*", "RL_.*", "RR_.*"],
            stiffness=20.0,
            damping=0.5,
        ),
        "arm": ImplicitActuatorCfg(
            joint_names_expr=["joint.*"],
            stiffness=40.0,
            damping=2.0,
        ),
    },
)