#include <memory>
#include <thread>
#include <chrono>
#include <vector>
#include <iostream>
#include <functional>

#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/float32.hpp"
#include "std_msgs/msg/float32_multi_array.hpp"
#include "visual_grasp/arm_control_interface.hpp"

using namespace std::chrono_literals;

class ArmCommandListener : public rclcpp::Node
{
public:
  ArmCommandListener(std::shared_ptr<ArmcontrolInterface> arm_interface)
      : Node("arm_command_listener"), arm_interface_(arm_interface)
  {
    pose_sub_ = this->create_subscription<std_msgs::msg::Float32MultiArray>(
        "/arm/target_pose", 10,
        std::bind(&ArmCommandListener::pose_callback, this, std::placeholders::_1));

    gripper_sub_ = this->create_subscription<std_msgs::msg::Float32>(
        "/arm/target_gripper", 10,
        std::bind(&ArmCommandListener::gripper_callback, this, std::placeholders::_1));

    RCLCPP_INFO(this->get_logger(), "话题监听服务已启动");
  }

private:
  void pose_callback(const std_msgs::msg::Float32MultiArray::SharedPtr msg)
  {
    if (msg->data.size() != 6) {
      RCLCPP_WARN(this->get_logger(), "位姿数据长度错误");
      return;
    }
    std::vector<float> pose_vec(msg->data.begin(), msg->data.end());
    RCLCPP_INFO(this->get_logger(), "执行位姿指令");

    arm_interface_->pubMovejpControl(pose_vec);
  }

  void gripper_callback(const std_msgs::msg::Float32::SharedPtr msg)
  {
    RCLCPP_INFO(this->get_logger(), "执行夹爪指令: %.2f", msg->data);
    arm_interface_->pubGriControl(msg->data);
  }

  std::shared_ptr<ArmcontrolInterface> arm_interface_;
  rclcpp::Subscription<std_msgs::msg::Float32MultiArray>::SharedPtr pose_sub_;
  rclcpp::Subscription<std_msgs::msg::Float32>::SharedPtr gripper_sub_;
};

int main(int argc, char **argv)
{
  rclcpp::init(argc, argv);
  auto arm_interface = std::make_shared<ArmcontrolInterface>();

  if (!arm_interface->initialize())
  {
    std::cerr << "初始化失败!" << std::endl;
    return -1;
  }

  arm_interface->start_executor();
  std::this_thread::sleep_for(1s);

  std::cout << "正在执行：张开夹爪 (5.0)..." << std::endl;
  arm_interface->pubGriControl(5.0);

  auto listener_node = std::make_shared<ArmCommandListener>(arm_interface);
  rclcpp::spin(listener_node);

  arm_interface->stop_executor();
  rclcpp::shutdown();
  return 0;
}
