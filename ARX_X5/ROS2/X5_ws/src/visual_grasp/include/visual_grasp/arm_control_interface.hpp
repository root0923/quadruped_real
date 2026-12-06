#pragma once
#include <rclcpp/rclcpp.hpp>
#include <arx5_arm_msg/msg/robot_cmd.hpp>
#include <std_msgs/msg/int32.hpp>
#include <arx5_arm_msg/msg/robot_status.hpp>
#include <std_msgs/msg/float32.hpp>
#include <std_msgs/msg/float32_multi_array.hpp>
#include <memory>
#include <thread>
#include <atomic>
#include <mutex>
#include <array>

using std::placeholders::_1;

class ArmcontrolInterface : public rclcpp::Node
{
public:
    ArmcontrolInterface();
    ~ArmcontrolInterface();

    bool initialize();

    void start_executor();

    void stop_executor();

    void setGripper(double position);

    void setEndEffectorPose(const std::vector<float>& end_pose);

    double getTargetGripper() const;
    std::array<double, 6> getTargetEndPose() const;

    struct currentArmStatus
    {
        std::array<double, 6> end_pos = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        std::array<double, 6> joint_pos = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        double gripper_pos = 0.0;
        int control_mode_ = 0;
    } ArmStatus;

    std::shared_ptr<rclcpp::Node> get_node() { return shared_from_this(); }

private:
    void setupPublishers();
    void setupSubscribers();

    void controlModeCallback(const std_msgs::msg::Int32::SharedPtr msg);
    void armStatusCallback(const arx5_arm_msg::msg::RobotStatus::SharedPtr msg);
    void updateArmStatus(const arx5_arm_msg::msg::RobotStatus::SharedPtr msg);

    void timerPublishCallback();

    rclcpp::Subscription<std_msgs::msg::Int32>::SharedPtr control_mode_sub_;
    rclcpp::Subscription<arx5_arm_msg::msg::RobotStatus>::SharedPtr robot_status_sub_;
    rclcpp::Publisher<arx5_arm_msg::msg::RobotCmd>::SharedPtr robot_cmd_publisher_;

    std::unique_ptr<std::thread> executor_thread_;
    std::atomic<bool> executor_running_{false};
    std::mutex status_mutex_;

    rclcpp::TimerBase::SharedPtr timer_;

    mutable std::mutex target_mutex_;

    arx5_arm_msg::msg::RobotCmd target_cmd_;

    double current_gripper_target_ = 5.0;

    const double publish_interval_sec_ = 1.05;
};
