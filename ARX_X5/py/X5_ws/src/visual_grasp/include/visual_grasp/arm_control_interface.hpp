#pragma once
#include <rclcpp/rclcpp.hpp>
#include <arx5_arm_msg/msg/robot_cmd.hpp>
#include <std_msgs/msg/int32.hpp>
#include <arx5_arm_msg/msg/robot_status.hpp>
#include <memory>
#include <thread>
#include <atomic>
#include <mutex>

using std::placeholders::_1;

class ArmcontrolInterface : public rclcpp::Node
{
public:
    ArmcontrolInterface();
    ~ArmcontrolInterface();

    bool initialize();

    void start_executor();

    void stop_executor();

    bool pubGriControl(double position);

    bool pubMovejControl(std::vector<float> joint_pos);

    bool pubMovejpControl(std::vector<float> end_pose);

    struct currentArmStatus
    {
        std::array<double, 6> end_pos = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        std::array<double, 6> joint_pos = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        double gripper_pos = 0.0;
        int control_mode_ = 0;
    } ArmStatus;

    bool isGripperReached(int target_position, double tolerance = 0.2);
    bool isMovejReached(const std::vector<float> &target_joint_pos, double tolerance = 0.1);
    bool isMovejpReached(const std::vector<float> &target_end_pose,
                         double position_tolerance = 0.005,
                         double orientation_tolerance = 0.05);

    std::shared_ptr<rclcpp::Node> get_node() { return shared_from_this(); }

private:
    void setupPublishers();
    void setupSubscribers();

    void controlModeCallback(const std_msgs::msg::Int32::SharedPtr msg);
    void armStatusCallback(const arx5_arm_msg::msg::RobotStatus::SharedPtr msg);

    void updateArmStatus(const arx5_arm_msg::msg::RobotStatus::SharedPtr msg);

    rclcpp::Subscription<std_msgs::msg::Int32>::SharedPtr control_mode_sub_;
    rclcpp::Subscription<arx5_arm_msg::msg::RobotStatus>::SharedPtr robot_status_sub_;
    rclcpp::Publisher<arx5_arm_msg::msg::RobotCmd>::SharedPtr robot_cmd_publisher_;

    std::unique_ptr<std::thread> executor_thread_;
    std::atomic<bool> executor_running_{false};
    std::mutex status_mutex_;
};
