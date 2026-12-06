from bimanual import SingleArm
from typing import Dict, Any
import numpy as np

def test_single_arm(single_arm: SingleArm, duration: float = 10.0, dt: float = 0.01):
    while(1):
        position = np.array([0.0, 0.0, 0.1])
        quaternion = np.array([1.0, 0.0, 0.0, 0.0])

        success = single_arm.set_ee_pose(pos=position, quat=quaternion)

        while(1):
            print("testing ...")

if __name__ == "__main__":
    arm_config: Dict[str, Any] = {
        "can_port": "can0",
        "type": 0,
    }
    single_arm = SingleArm(arm_config)
    test_single_arm(single_arm)
