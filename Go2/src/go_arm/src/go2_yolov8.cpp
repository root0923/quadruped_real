#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <std_msgs/msg/float32_multi_array.hpp>
#include <std_msgs/msg/bool.hpp>
#include <sensor_msgs/msg/camera_info.hpp>

#include <geometry_msgs/msg/pose_stamped.hpp>

#include <go_arm/msg/photos_data.hpp>

#include <Eigen/Dense>
#include <Eigen/Geometry>

#include <regex>
#include <cmath>
#include <vector>
#include <array>
#include <locale>
#include <atomic>
#include <string>

class ModelToArmNode : public rclcpp::Node
{
public:
  ModelToArmNode()
  : Node("model_to_arm_node"),
    got_cam_info_(false),
    current_idx_(0),

    fixed_q_(0.68612624, -0.33200658, 0.31209490, 0.56709716)
  {
    cam_info_sub_ = this->create_subscription<sensor_msgs::msg::CameraInfo>(
      "/camera/color/camera_info", 10,
      std::bind(&ModelToArmNode::cameraInfoCallback, this, std::placeholders::_1));

    model_sub_ = this->create_subscription<std_msgs::msg::String>(
      "/model_output", 10,
      std::bind(&ModelToArmNode::modelCallback, this, std::placeholders::_1));

    photo_sub = this->create_subscription<go_arm::msg::PhotosData>(
      "/photo_data",10,
      std::bind(&ModelToArmNode::PhotoDataCallback, this, std::placeholders::_1)
    );

    ee_sub_ = this->create_subscription<std_msgs::msg::Float32MultiArray>(
        "/end_effector/pose", 10,
        std::bind(&ModelToArmNode::endEffectorCallback, this, std::placeholders::_1));

    result_sub_ = this->create_subscription<std_msgs::msg::Bool>(
      "/pick_place_result", 10,
      std::bind(&ModelToArmNode::pickResultCallback, this, std::placeholders::_1));

    pose_pub_ = this->create_publisher<std_msgs::msg::Float64MultiArray>(
      "/arm_end_pose_quaternion", 10);

    R_ << -0.02015405,  0.00116609, 0.99979621,
          -0.99966663,  -0.01616505,  -0.02013258,
           0.01613828,  -0.99986866,  0.00149149;

    T_ << 0.06138042,
          0.03952663,
          0.08817381;

    RCLCPP_INFO(this->get_logger(), "ModelToArmNode 启动，等待 camera_info 和 model_output...");
  }

private:
  void cameraInfoCallback(const sensor_msgs::msg::CameraInfo::SharedPtr info)
  {

    fx_ = 602.80853585 ;
    fy_ = 602.7295483;
    cx_ = 316.04197952;
    cy_ = 250.06591446;
    got_cam_info_ = true;

    RCLCPP_INFO(this->get_logger(),
                "Got camera intrinsics: fx=%.2f, fy=%.2f, cx=%.2f, cy=%.2f",
                fx_, fy_, cx_, cy_);

    cam_info_sub_.reset();
  }

  void PhotoDataCallback(const go_arm::msg::PhotosData::SharedPtr msg)
  {
    if(!msg){
      return;
    }
    go_arm::msg::PhotosData p_msg;

    p_msg.cx_i = msg->cx_i;
    p_msg.cy_i = msg->cy_i;
    p_msg.depth = msg->depth;
    p_msg.angle_str = msg->angle_str;

    if(p_msg.angle_str == "N/A") return;

    if(photoVector.empty()){
      photoVector.push_back(p_msg);

    }else{
      photoVector[0] = p_msg;

    }
  }

  void endEffectorCallback(
      const std_msgs::msg::Float32MultiArray::SharedPtr msg)
  {

      if (msg->data.size() < 6) {
          RCLCPP_WARN(this->get_logger(), "末端位姿数据长度不足6");
          return;
      }

      std::lock_guard<std::mutex> lock(mtx_);
      cur_.header.frame_id = "base_link";
      cur_.header.stamp = this->now();

      Cur_pose_xyz[0] = msg->data[0];
      Cur_pose_xyz[1] = msg->data[1];
      Cur_pose_xyz[2] = msg->data[2];
      Cur_pose_rpy[0] = msg->data[3];
      Cur_pose_rpy[1] = msg->data[4];
      Cur_pose_rpy[2] = msg->data[5];

      got_ee_ = true;

      RCLCPP_DEBUG(this->get_logger(),
                  "更新当前位姿: [x=%.3f, y=%.3f, z=%.3f]",
                  cur_.pose.position.x,
                  cur_.pose.position.y,
                  cur_.pose.position.z);
  }

  Eigen::Matrix3d eulerToRotationMatrix(const Eigen::Vector3d& rpy) {
      double roll = rpy(0);
      double pitch = rpy(1);
      double yaw = rpy(2);

      Eigen::AngleAxisd roll_angle(roll, Eigen::Vector3d::UnitX());
      Eigen::AngleAxisd pitch_angle(pitch, Eigen::Vector3d::UnitY());
      Eigen::AngleAxisd yaw_angle(yaw, Eigen::Vector3d::UnitZ());

      Eigen::Matrix3d R = (yaw_angle * pitch_angle * roll_angle).toRotationMatrix();
      return R;
  }

  void modelCallback(const std_msgs::msg::String::SharedPtr msg)
  {
    if (!got_cam_info_)
    {
      RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
                            "还没收到 camera_info，无法计算 3D 坐标");
      return;
    }

    if (!got_ee_)
    {
      RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
                            "还没收到 /end_effector/pose，当前末端位姿未知，无法换算目标");
      return;
    }

    const std::string &s = msg->data;
    RCLCPP_INFO(this->get_logger(), "收到 /model_output: %s", s.c_str());

    if(!photoVector.size())
    {
      RCLCPP_INFO(this->get_logger(), "没收到坐标");
      photoVector.clear();
      return;
    }

    detections_.clear();

    for (auto it = photoVector.begin(); it != photoVector.end(); ++it)
    {

      double u = it->cx_i;
      double v = it->cy_i;
      double Z = it->depth;

      if (!std::isfinite(Z) || Z <= 0.0) {
        RCLCPP_WARN(this->get_logger(),
                    "深度无效(%.3f)，跳过该检测", Z);
        continue;
      }

      double angle_deg = 0.0;
      try {
        angle_deg = std::stod(it->angle_str);
      } catch (const std::exception &e) {
        RCLCPP_WARN(this->get_logger(),
                    "角度字符串 \"%s\" 无法解析，跳过该检测",
                    it->angle_str.c_str());
        continue;
      }

      RCLCPP_INFO(this->get_logger(),
      "The yolo inpest data: x=%.2f, y=%.2f, z=%.2f, depth=%.2f",
      u, v, Z, angle_deg);

      double Xc = (u - cx_) * Z / fx_;
      double Yc = (v - cy_) * Z / fy_;
      RCLCPP_WARN(this->get_logger(),"The camera xy:{%.3f, %.3f}",Xc, Yc);
      Eigen::Vector3d p_cam(Xc, Yc, Z);

      Eigen::Vector3d p_base = R_ * p_cam + T_;

      Eigen::Matrix3d R_tobase = eulerToRotationMatrix(Cur_pose_rpy);

      Eigen::Vector3d P_base = R_tobase * p_base + Cur_pose_xyz;

      Eigen::Vector3d target_xyz = P_base + Eigen::Vector3d(0, 0.00, 0.03);

      double angle_rad = angle_deg * M_PI / 180.0;
      roll = angle_rad;
      pitch = 1.5;
      yaw = -1.5;
      RCLCPP_INFO(this->get_logger(),
                  "目标姿态: roll=%.3f pitch=%.3f yaw=%.3f (angle=%.1f°)",
                  roll, pitch, yaw, angle_deg);

      Eigen::Vector3d target_rpy = Cur_pose_rpy;

      double final_r = roll;
      double final_p = pitch;
      double final_y = yaw;

      if (!std::isfinite(target_xyz.x()) ||
          !std::isfinite(target_xyz.y()) ||
          !std::isfinite(target_xyz.z())) {
        RCLCPP_ERROR(this->get_logger(),
                     "目标位姿含非有限值 [%.3f %.3f %.3f]，丢弃该检测",
                     target_xyz.x(), target_xyz.y(), target_xyz.z());
        continue;
      }

      detections_.push_back({
        target_xyz.x(), target_xyz.y(), target_xyz.z(),
        final_r, final_p, final_y,
        angle_deg
      });

      RCLCPP_INFO(this->get_logger(),
                  "检测到目标 %zu: [%.3f, %.3f, %.3f], roll=%.3f, pitch=%.3f, yaw=%.3f, angle=%.1f°",
                  detections_.size(),
                  target_xyz.x(), target_xyz.y(), target_xyz.z(),
                  roll, pitch, yaw, angle_deg);
    }

    if (detections_.empty())
    {
      RCLCPP_WARN(this->get_logger(), "无法提取任何检测结果");
      return;
    }

    current_idx_ = 0;
    publishDetection(current_idx_);
  }

  void publishDetection(std::size_t idx)
  {
    if (idx >= detections_.size())
      return;

    std_msgs::msg::Float64MultiArray msg;
    msg.data.assign(detections_[idx].begin(), detections_[idx].end());
    pose_pub_->publish(msg);

    RCLCPP_INFO(this->get_logger(),
                "发布第 %zu 个目标到 /arm_end_pose_quaternion (欧拉角 + angle_deg)", idx + 1);
  }

  void pickResultCallback(const std_msgs::msg::Bool::SharedPtr msg)
  {
    if (msg->data)
      RCLCPP_INFO(this->get_logger(), "第 %zu 个目标抓取成功", current_idx_ + 1);
    else
      RCLCPP_WARN(this->get_logger(), "第 %zu 个目标抓取失败", current_idx_ + 1);

    ++current_idx_;
    if (current_idx_ < detections_.size())
    {
      publishDetection(current_idx_);
    }
    else
    {
      RCLCPP_INFO(this->get_logger(), "所有 %zu 个目标已处理完毕", detections_.size());
    }
  }

private:
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr cam_info_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr model_sub_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr result_sub_;
  rclcpp::Subscription<go_arm::msg::PhotosData>::SharedPtr photo_sub;
  rclcpp::Subscription<std_msgs::msg::Float32MultiArray>::SharedPtr ee_sub_;
  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr pose_pub_;

  double fx_, fy_, cx_, cy_;
  double roll = 0.0, pitch = 0.0;
  double yaw = 0.0;
  bool got_cam_info_;

  std::atomic<bool> got_ee_{false};
  Eigen::Quaterniond fixed_q_;

  Eigen::Matrix3d R_;
  Eigen::Vector3d T_;
  Eigen::Vector3d Cur_pose_xyz;
  Eigen::Vector3d Cur_pose_rpy;

  std::vector<std::array<double, 7>> detections_;
  std::size_t current_idx_;
  std::mutex mtx_;

  geometry_msgs::msg::PoseStamped cur_;

  std::vector<go_arm::msg::PhotosData> photoVector;
};

int main(int argc, char **argv)
{
  setlocale(LC_ALL, "");
  rclcpp::init(argc, argv);
  auto node = std::make_shared<ModelToArmNode>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
