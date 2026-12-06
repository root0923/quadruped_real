#pragma once

#include <rclcpp/rclcpp.hpp>
#include "arx5_arm_msg/msg/robot_cmd.hpp"
#include "arx5_arm_msg/msg/robot_status.hpp"
#include <array>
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

    int last_mode_;
    bool is_joint_moving_;
    bool is_cartesian_moving_;

    std::array<double, 6> sim_joint_pos_start_;
    std::array<double, 6> sim_joint_pos_end_;
    std::array<double, 6> current_joint_pos_;
    int joint_move_cycles_;

    std::array<double, 6> sim_cartesian_start_;
    std::array<double, 6> sim_cartesian_end_;
    std::array<double, 6> current_cartesian_pos_;
    int cartesian_move_cycles_;

    arx5_arm_msg::msg::RobotCmd current_input_cmd_;
};

}
