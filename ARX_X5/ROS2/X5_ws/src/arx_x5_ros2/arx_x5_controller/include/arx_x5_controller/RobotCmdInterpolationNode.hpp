#pragma once

#include <rclcpp/rclcpp.hpp>
#include "arx5_arm_msg/msg/robot_cmd.hpp"
#include "arx5_arm_msg/msg/robot_status.hpp"
#include <array>
#include <chrono>
#include <std_msgs/msg/float32_multi_array.hpp>

namespace arx::x5 {

class RobotCmdInterpolationNode : public rclcpp::Node {
public:
    RobotCmdInterpolationNode();

    void publishMode3(const arx5_arm_msg::msg::RobotCmd& cmd);

private:

    void Cmd2Callback(const arx5_arm_msg::msg::RobotCmd::SharedPtr input);
    void RobotStatusCallback(const arx5_arm_msg::msg::RobotStatus::SharedPtr msg);
    void timerCallback();

    rclcpp::Subscription<arx5_arm_msg::msg::RobotCmd>::SharedPtr cmd_li_subscriber_;
    rclcpp::Subscription<arx5_arm_msg::msg::RobotStatus>::SharedPtr robot_status_sub_;

    rclcpp::Publisher<arx5_arm_msg::msg::RobotCmd>::SharedPtr cmd_publisher_;
    rclcpp::Publisher<std_msgs::msg::Float32MultiArray>::SharedPtr end_pose_pub_;

    rclcpp::TimerBase::SharedPtr timer_;

    std::array<double, 6> setpoint_;
    double u_;
    std::chrono::steady_clock::time_point last_tick_;

    int last_mode_;
    bool has_command_;
    bool has_status_;
    bool tracking_;

    std::array<double, 6> current_joint_pos_;
    std::array<double, 6> current_cartesian_pos_;

    arx5_arm_msg::msg::RobotCmd current_input_cmd_;
};

}
