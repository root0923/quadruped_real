"""
* 2025无人系统具身智能算法挑战赛 专用代码
* 版权所有 (c) 2025 无人系统具身智能算法挑战赛组委会
*
* 本源码仅限本赛事参赛团队在比赛过程中使用，
* 禁止任何形式的商业用途、非授权传播或用于其他非比赛场景。
*
* 依照 GNU 通用公共许可证（GPL）条款授权：
* 参赛者可基于赛事目的对源码进行修改和扩展，
* 但修改后的代码仍受限于本声明的约束条款。
*
* 本源码按"现状"提供，组委会不承担任何明示或暗示的担保责任，
* 包括但不限于适销性或特定用途适用性的保证。
"""

import os

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import Pose

import cv2
import numpy as np
from ultralytics import YOLO
from cv_bridge import CvBridge, CvBridgeError
from ament_index_python.packages import get_package_share_directory
from go_arm.msg import Mycaryolo
from go_arm.msg import PhotosData

PACKAGE_NAME = 'go2_scale'
DEFAULT_MODEL_NAME = 'best.pt'


def resolve_model_path(model_name=DEFAULT_MODEL_NAME):
    candidates = []
    try:
        share = get_package_share_directory(PACKAGE_NAME)
        candidates.append(os.path.join(share, 'weights', model_name))
        candidates.append(os.path.join(share, model_name))
    except Exception:
        pass
    here = os.path.dirname(os.path.abspath(__file__))
    candidates.append(os.path.join(here, model_name))
    candidates.append(os.path.join(os.getcwd(), model_name))
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


class YoloPublisher(Node):
    def __init__(self):
        super().__init__('go2_yolov8')

        self.publisher_ = self.create_publisher(Mycaryolo, 'mycaryolo', 10)
        self.publisher_photo = self.create_publisher(PhotosData, 'photo_data', 10)
        self.annotated_pub = self.create_publisher(Image, 'yolo_annotated_image', 10)

        self.camera_info_sub = self.create_subscription(
            CameraInfo,
            '/camera/color/camera_info',
            self.camera_info_callback,
            10
        )
        self.rgb_sub = self.create_subscription(
            Image,
            '/camera/color/image_raw',
            self.rgb_image_callback,
            10
        )
        self.depth_sub = self.create_subscription(
            Image,
            '/camera/depth/image_rect_raw',
            self.depth_image_callback,
            10
        )

        self.bridge = CvBridge()

        self.fx = self.fy = self.cx = self.cy = None
        self.rgb_image = None
        self.depth_image = None

        self.depth_encoding = None
        self.depth_scale = 1.0

        self.show_image = False

        self.get_logger().info("YoloPublisher 节点已启动")

    def camera_info_callback(self, msg: CameraInfo):
        self.fx, self.fy = msg.k[0], msg.k[4]
        self.cx, self.cy = msg.k[2], msg.k[5]

        self.get_logger().info(
            f"Got intrinsics fx={self.fx}, fy={self.fy}, cx={self.cx}, cy={self.cy}"
        )

        self.destroy_subscription(self.camera_info_sub)

    def rgb_image_callback(self, msg: Image):
        try:
            self.rgb_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        except CvBridgeError as e:
            self.get_logger().error(f"CvBridge RGB Error: {e}")

    def depth_image_callback(self, msg: Image):
        try:
            self.depth_encoding = msg.encoding

            if msg.encoding == "16UC1":
                depth_img_16u = self.bridge.imgmsg_to_cv2(msg, "16UC1")
                self.depth_image = depth_img_16u.astype(np.float32) * 0.001
                self.depth_scale = 1.0
            elif msg.encoding == "32FC1":
                self.depth_image = self.bridge.imgmsg_to_cv2(msg, "32FC1")
                self.depth_scale = 1.0
            else:
                self.depth_image = self.bridge.imgmsg_to_cv2(msg, "passthrough")
                self.depth_scale = 1.0
                self.get_logger().warn(f"未知深度编码 {msg.encoding}，使用 passthrough")

            if self.rgb_image is not None:
                self.process_yolo_results()

        except CvBridgeError as e:
            self.get_logger().error(f"CvBridge Depth Error: {e}")
        except Exception as e:
            self.get_logger().error(f"Depth processing error: {e}")

    def process_yolo_results(self):
        if self.fx is None:
            return

        if self.rgb_image is None:
            return

        detections = detect_blue_objects(
            image=self.rgb_image,
            min_area=500,
            depth_image=self.depth_image,
            depth_scale=self.depth_scale
            )

        for idx, det in enumerate(detections):
                x1, y1, x2, y2 = det['box']
                cx_i, cy_i = det['center']
                conf = det['conf']
                name = det['name']
                cx_pix = (x1 + x2) / 2.0
                cy_pix = (y1 + y2) / 2.0
                cx_i, cy_i = int(cx_pix), int(cy_pix)

                depth = float('nan')
                if (
                    self.depth_image is not None and
                    0 <= cy_i < self.depth_image.shape[0] and
                    0 <= cx_i < self.depth_image.shape[1]
                ):
                    depth_raw = float(self.depth_image[cy_i, cx_i])
                    depth = depth_raw * self.depth_scale

                roi = self.rgb_image[y1:y2, x1:x2]
                bottle_angle = None
                if roi.size > 0:
                    bottle_angle = self.compute_2d_tilt(roi)
                box_x = x2 - x1
                box_y = y2 - y1
                if box_x > box_y :
                    angle_str = str(-90.0)
                else:
                    angle_str = str(0.0)

                label = f"({cx_i},{cy_i},{depth:.2f}m,{angle_str})"

                photos_data = PhotosData()
                photos_data.cx_i = cx_i
                photos_data.cy_i = cy_i
                photos_data.depth = depth
                photos_data.angle_str = angle_str
                self.publisher_photo.publish(photos_data)

                cv2.rectangle(self.rgb_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    self.rgb_image,
                    label,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 255),
                    2
                )

                msg = Mycaryolo()

                msg.xmin = int(x1)
                msg.ymin = int(y1)
                msg.xmax = int(x2)
                msg.ymax = int(y2)
                msg.conf = conf
                msg.name = name
                msg.pose = Pose()

                if not np.isnan(depth) and depth > 0.0:
                    cam_x, cam_y, cam_z = self.convert_pixel_to_camera_coordinates(
                        cx_pix, cy_pix, depth
                    )
                    msg.pose.position.x = cam_x
                    msg.pose.position.y = cam_y
                    msg.pose.position.z = cam_z
                    self.publisher_.publish(msg)
                else:
                    self.get_logger().debug("Invalid depth, skipping pose publish")

        try:
            annotated_msg = self.bridge.cv2_to_imgmsg(self.rgb_image, encoding="bgr8")
            self.annotated_pub.publish(annotated_msg)
        except CvBridgeError as e:
            self.get_logger().error(f"Annotated image conversion failed: {e}")

        if self.show_image:
            try:
                cv2.imshow("YOLO Detection", self.rgb_image)
                cv2.waitKey(1)
            except Exception as e:
                self.get_logger().warning(f"cv2 imshow failed: {e}")
                self.show_image = False

    def compute_2d_tilt(self, roi):
        try:
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            blur = cv2.GaussianBlur(gray, (5, 5), 0)
            edges = cv2.Canny(blur, 50, 150)
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
            closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

            contours, _ = cv2.findContours(
                closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            if not contours:
                return None

            cnt = max(contours, key=cv2.contourArea)
            rect = cv2.minAreaRect(cnt)
            w, h = rect[1]
            angle = rect[2]

            if w < h:
                return angle
            else:
                if angle > 0:
                    return angle - 90
                else:
                    return angle + 90

        except Exception as e:
            self.get_logger().warning(f"Compute tilt failed: {e}")
            return None

    def convert_pixel_to_camera_coordinates(self, u: float, v: float, depth: float):
        x = (u - self.cx) * depth / self.fx
        y = (v - self.cy) * depth / self.fy
        z = depth
        return x, y, z


def detect_blue_objects(image, min_area=500, depth_image=None, depth_scale=1.0,
                        conf_thres=0.5, model_name=DEFAULT_MODEL_NAME):
    if image is None:
        return []

    model = getattr(detect_blue_objects, "_model", None)
    if model is None:
        model_path = resolve_model_path(model_name)
        if model_path is None:
            if not getattr(detect_blue_objects, "_warned", False):
                print(f"[detect_blue_objects] 未找到权重 {model_name}")
                detect_blue_objects._warned = True
            return []

        model = YOLO(model_path)
        detect_blue_objects._model = model

    results = model.predict(source=image, conf=conf_thres, verbose=False)

    best = None
    max_area = 0

    for r in results:
        if r.boxes is None or len(r.boxes) == 0:
            continue

        boxes = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        clss = r.boxes.cls.cpu().numpy().astype(int)

        for (x1, y1, x2, y2), conf, cl in zip(boxes, confs, clss):
            area = float((x2 - x1) * (y2 - y1))
            if area < min_area:
                continue
            if area > max_area:
                max_area = area
                best = (x1, y1, x2, y2, float(conf), r.names[int(cl)])

    if best is None:
        return []

    x1, y1, x2, y2, conf, name = best
    x, y = int(round(x1)), int(round(y1))
    w, h = int(round(x2 - x1)), int(round(y2 - y1))
    cx, cy = x + w // 2, y + h // 2

    depth = float('nan')
    if depth_image is not None:
        if 0 <= cy < depth_image.shape[0] and 0 <= cx < depth_image.shape[1]:
            depth = float(depth_image[cy, cx]) * depth_scale

    return [{
        'box': (x, y, x + w, y + h),
        'center': (cx, cy),
        'area': int(max_area),
        'conf': conf,
        'name': name,
        'depth': depth
    }]


def main(args=None):
    rclpy.init(args=args)
    node = YoloPublisher()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
