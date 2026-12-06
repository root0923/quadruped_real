from bimanual import BimanualArm
import numpy as np
from typing import Dict, Any

def test_dual_arm(dual_arm: BimanualArm, duration: float = 10.0, dt: float = 0.01):
    while(1):
        left_position = np.array([0.0, 0.0, 0.1])
        left_orientation = np.array([1.0, 0.0, 0.0, 0.0])

        right_position = np.array([0.0, 0.0, 0.1])
        right_orientation = np.array([1.0, 0.0, 0.0, 0.0])

        poses = {
            'left': (left_position, left_orientation),
            'right': (right_position, right_orientation)
        }
        dual_arm.set_ee_pose(poses)

if __name__ == "__main__":
    left_arm_config: Dict[str, Any] = {
        "can_port": "can1",
    }
    right_arm_config: Dict[str, Any] = {
        "can_port": "can0",
    }

    bimanual_arm = BimanualArm(left_arm_config, right_arm_config)

    test_dual_arm(bimanual_arm)
