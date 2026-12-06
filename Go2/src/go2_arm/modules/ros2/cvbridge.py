"""cv_bridge 的统一入口。

真机 NX 上 cv_bridge 必须在 cv2 之后导入：先导入 numpy 再导入 cv_bridge 会让 cv_bridge_boost
初始化报错（SystemError: initialization of cv_bridge_boost raised unreported exception）。
官方给 go2_yolov8 做的"torch 必须最先加载"修复是同一个问题。所有脚本都从这里导入 cv_bridge。
"""
import cv2  # noqa: F401  必须先于 cv_bridge
from cv_bridge import CvBridge, CvBridgeError  # noqa: F401,E402
