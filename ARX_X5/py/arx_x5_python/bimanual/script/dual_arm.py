from typing import List, Tuple, Union, Optional, Dict, Any
import numpy as np
from .single_arm import SingleArm

class BimanualArm:

    def __init__(
        self, left_arm_config: Dict[str, Any], right_arm_config: Dict[str, Any]
    ):
        self.left_arm = SingleArm(left_arm_config)
        self.right_arm = SingleArm(right_arm_config)

    def go_home(self) -> Dict[str, bool]:
        return {"left": self.left_arm.go_home(), "right": self.right_arm.go_home()}

    def gravity_compensation(self) -> Dict[str, bool]:
        return {
            "left": self.left_arm.gravity_compensation(),
            "right": self.right_arm.gravity_compensation(),
        }

    def get_joint_names(self, arm: str = "both") -> Dict[str, List[str]]:
        if arm == "both":
            return {
                "left": self.left_arm.get_joint_names(),
                "right": self.right_arm.get_joint_names(),
            }
        elif arm == "left":
            return {"left": self.left_arm.get_joint_names()}
        elif arm == "right":
            return {"right": self.right_arm.get_joint_names()}
        else:
            raise ValueError("Invalid arm specified. Use 'left', 'right', or 'both'.")

    def set_joint_positions(
        self,
        positions: Dict[str, Union[float, List[float], np.ndarray]],
        joint_names: Optional[Dict[str, Union[str, List[str]]]] = None,
        **kwargs
    ):
        if "left" in positions:
            self.left_arm.set_joint_positions(
                positions["left"],
                joint_names.get("left") if joint_names else None,
                **kwargs
            )
        if "right" in positions:
            self.right_arm.set_joint_positions(
                positions["right"],
                joint_names.get("right") if joint_names else None,
                **kwargs
            )

    def get_joint_positions(
        self,
        arm: str = "both",
        joint_names: Optional[Dict[str, Union[str, List[str]]]] = None,
    ) -> Dict[str, np.ndarray]:
        result = {}
        if arm in ["left", "both"]:
            result["left"] = self.left_arm.get_joint_positions(
                joint_names.get("left") if joint_names else None
            )
        if arm in ["right", "both"]:
            result["right"] = self.right_arm.get_joint_positions(
                joint_names.get("right") if joint_names else None
            )
        return result

    def get_joint_velocities(
        self,
        arm: str = "both",
        joint_names: Optional[Dict[str, Union[str, List[str]]]] = None,
    ) -> Dict[str, np.ndarray]:
        result = {}
        if arm in ["left", "both"]:
            result["left"] = self.left_arm.get_joint_velocities(
                joint_names.get("left") if joint_names else None
            )
        if arm in ["right", "both"]:
            result["right"] = self.right_arm.get_joint_velocities(
                joint_names.get("right") if joint_names else None
            )
        return result

    def set_ee_pose(self, poses: Dict[str, Tuple[np.ndarray, np.ndarray]]):
        if "left" in poses:
            position, orientation = poses["left"]
            self.left_arm.set_ee_pose(position, orientation)

        if "right" in poses:
            position, orientation = poses["right"]
            self.right_arm.set_ee_pose(position, orientation)

    def set_ee_pose_rpy(
        self,
        xyzrpy: Dict[str, Tuple[np.ndarray]],
        **kwargs
    ) -> bool:
        if "left" in xyzrpy:
            position, orientation = xyzrpy["left"]
            self.left_arm.set_ee_pose_rpy(position, orientation)

        if "right" in xyzrpy:
            position, orientation = xyzrpy["right"]
            self.right_arm.set_ee_pose_rpy(position, orientation)

    def get_ee_pose(
        self, arm: str = "both"
    ) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        result = {}
        if arm in ["left", "both"]:
            result["left"] = self.left_arm.get_ee_pose()
        if arm in ["right", "both"]:
            result["right"] = self.right_arm.get_ee_pose()
        return result
