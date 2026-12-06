#include "visual_grasp/arm_control_interface.hpp"
#include <rclcpp/executors/multi_threaded_executor.hpp>

ArmcontrolInterface::ArmcontrolInterface() : Node("arm_control_node")
{

}

ArmcontrolInterface::~ArmcontrolInterface()
{
    stop_executor();
}

bool ArmcontrolInterface::initialize()
{
    try
    {

        setupPublishers();
        setupSubscribers();

        RCLCPP_INFO(this->get_logger(), "Arm control interface initialized successfully");
        return true;
    }
    catch (const std::exception &e)
    {
        RCLCPP_ERROR(this->get_logger(),
                     "Failed to initialize arm control interface: %s", e.what());
        return false;
    }
}

void ArmcontrolInterface::start_executor()
{
    if (executor_running_)
    {
        return;
    }

    executor_running_ = true;
    executor_thread_ = std::make_unique<std::thread>([this]()
                                                     {
        rclcpp::executors::MultiThreadedExecutor executor;
        executor.add_node(this->shared_from_this());

        RCLCPP_INFO(this->get_logger(), "Multi-threaded executor started");

        while (rclcpp::ok() && executor_running_) {
            executor.spin_once(std::chrono::milliseconds(100));
        }

        executor.remove_node(this->shared_from_this());
        RCLCPP_INFO(this->get_logger(), "Multi-threaded executor stopped"); });
}

void ArmcontrolInterface::stop_executor()
{
    executor_running_ = false;
    if (executor_thread_ && executor_thread_->joinable())
    {
        executor_thread_->join();
        executor_thread_.reset();
    }
}

void ArmcontrolInterface::controlModeCallback(const std_msgs::msg::Int32::SharedPtr msg)
{
    std::lock_guard<std::mutex> lock(status_mutex_);
    ArmStatus.control_mode_ = msg->data;
    RCLCPP_DEBUG(this->get_logger(), "Control mode updated: %d", msg->data);
}

void ArmcontrolInterface::updateArmStatus(const arx5_arm_msg::msg::RobotStatus::SharedPtr msg)
{
    std::lock_guard<std::mutex> lock(status_mutex_);
    ArmStatus.end_pos = msg->end_pos;
    for (size_t i = 0; i < 6; ++i)
    {
        ArmStatus.joint_pos[i] = msg->joint_pos[i];
    }
    ArmStatus.gripper_pos = msg->joint_pos[6];
}

void ArmcontrolInterface::armStatusCallback(const arx5_arm_msg::msg::RobotStatus::SharedPtr msg)
{
    updateArmStatus(msg);
    RCLCPP_DEBUG(this->get_logger(), "Arm status updated");
}

void ArmcontrolInterface::setupPublishers()
{
    try
    {

        robot_cmd_publisher_ = this->create_publisher<arx5_arm_msg::msg::RobotCmd>(
            "/arm_cmd_li", 10);

        RCLCPP_INFO(this->get_logger(), "Robot command publisher created");
    }
    catch (const std::exception &e)
    {
        RCLCPP_ERROR(this->get_logger(), "Failed to setup publishers: %s", e.what());
        throw;
    }
}

void ArmcontrolInterface::setupSubscribers()
{
    try
    {
        control_mode_sub_ = this->create_subscription<std_msgs::msg::Int32>(
            "/current_control_mode", 10,
            std::bind(&ArmcontrolInterface::controlModeCallback, this, _1));

        robot_status_sub_ = this->create_subscription<arx5_arm_msg::msg::RobotStatus>(
            "/arm_status", 10,
            std::bind(&ArmcontrolInterface::armStatusCallback, this, _1));

        RCLCPP_INFO(this->get_logger(), "Subscribers setup completed");
    }
    catch (const std::exception &e)
    {
        RCLCPP_ERROR(this->get_logger(), "Failed to setup subscribers: %s", e.what());
        throw;
    }
}

bool ArmcontrolInterface::pubGriControl(double position)
{
    if (position < 0 || position > 5)
    {
        RCLCPP_ERROR(this->get_logger(), "Gripper position out of range: %f, should be 0-5", position);
        return false;
    }

    try
    {
        auto message = arx5_arm_msg::msg::RobotCmd();
        message.mode = 5;

        {
            std::lock_guard<std::mutex> lock(status_mutex_);
            message.joint_pos = ArmStatus.joint_pos;
        }

        message.gripper = position;

        robot_cmd_publisher_->publish(message);

        RCLCPP_INFO(this->get_logger(), "Gripper control command published: position=%f", position);

        auto start_time = this->now();
        while (rclcpp::ok() && (this->now() - start_time) < rclcpp::Duration(30, 0))
        {
            if (this->isGripperReached(static_cast<int>(position)))
            {
                RCLCPP_INFO(this->get_logger(), "Gripper reached target position");
                return true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }

        RCLCPP_WARN(this->get_logger(), "Gripper control timeout");
        return false;
    }
    catch (const std::exception &e)
    {
        RCLCPP_ERROR(this->get_logger(), "Failed to publish gripper control: %s", e.what());
        return false;
    }
}

bool ArmcontrolInterface::pubMovejControl(std::vector<float> joint_pos)
{
    if (joint_pos.size() != 6)
    {
        RCLCPP_ERROR(this->get_logger(), "Joint position vector size should be 6, got %zu", joint_pos.size());
        return false;
    }

    try
    {
        auto message = arx5_arm_msg::msg::RobotCmd();
        message.mode = 5;

        for (size_t i = 0; i < 6; ++i)
        {
            message.joint_pos[i] = static_cast<double>(joint_pos[i]);
        }

        robot_cmd_publisher_->publish(message);

        RCLCPP_INFO(this->get_logger(), "Movej command published");

        auto start_time = this->now();
        while (rclcpp::ok() && (this->now() - start_time) < rclcpp::Duration(30, 0))
        {
            if (this->isMovejReached(joint_pos))
            {
                RCLCPP_INFO(this->get_logger(), "Movej reached target position");
                return true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }

        RCLCPP_WARN(this->get_logger(), "Movej control timeout");
        return false;
    }
    catch (const std::exception &e)
    {
        RCLCPP_ERROR(this->get_logger(), "Failed to publish movej control: %s", e.what());
        return false;
    }
}

bool ArmcontrolInterface::pubMovejpControl(std::vector<float> end_pose)
{
    if (end_pose.size() != 6)
    {
        RCLCPP_ERROR(this->get_logger(), "End pose vector size should be 6, got %zu", end_pose.size());
        return false;
    }

    try
    {
        auto message = arx5_arm_msg::msg::RobotCmd();
        message.header.stamp = this->now();
        message.header.frame_id = "arm_base";
        message.mode = 4;

        for (size_t i = 0; i < 6; ++i)
        {
            message.end_pos[i] = static_cast<double>(end_pose[i]);
        }

        robot_cmd_publisher_->publish(message);

        RCLCPP_INFO(this->get_logger(), "Movejp command published");

        auto start_time = this->now();
        while (rclcpp::ok() && (this->now() - start_time) < rclcpp::Duration(30, 0))
        {
            if (this->isMovejpReached(end_pose))
            {
                RCLCPP_INFO(this->get_logger(), "Movejp reached target position");
                return true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }

        RCLCPP_WARN(this->get_logger(), "Movejp control timeout");
        return false;
    }
    catch (const std::exception &e)
    {
        RCLCPP_ERROR(this->get_logger(), "Failed to publish movejp control: %s", e.what());
        return false;
    }
}

bool ArmcontrolInterface::isGripperReached(int target_position, double tolerance)
{
    if (target_position < 0 || target_position > 5)
    {
        RCLCPP_WARN(this->get_logger(), "目标夹爪位置超出范围: %d", target_position);
        return false;
    }

    std::lock_guard<std::mutex> lock(status_mutex_);
    double target_gripper = static_cast<double>(target_position);
    double current_gripper = ArmStatus.gripper_pos;
    double error = std::abs(current_gripper - target_gripper);

    bool reached = (error <= tolerance);

    if (reached)
    {
        RCLCPP_DEBUG(this->get_logger(), "夹爪到达目标位置: 当前=%.3f, 目标=%d, 误差=%.3f",
                     current_gripper, target_position, error);
    }

    return reached;
}

bool ArmcontrolInterface::isMovejReached(const std::vector<float> &target_joint_pos, double tolerance)
{
    if (target_joint_pos.size() != 6)
    {
        RCLCPP_WARN(this->get_logger(), "目标关节位置向量大小错误: %zu", target_joint_pos.size());
        return false;
    }

    std::lock_guard<std::mutex> lock(status_mutex_);
    double max_error = 0.0;
    bool all_reached = true;

    for (size_t i = 0; i < 6; ++i)
    {
        double target = static_cast<double>(target_joint_pos[i]);
        double current = ArmStatus.joint_pos[i];
        double error = std::abs(current - target);

        if (error > tolerance)
        {
            all_reached = false;
        }

        if (error > max_error)
        {
            max_error = error;
        }
    }

    if (all_reached)
    {
        RCLCPP_DEBUG(this->get_logger(), "关节运动完成: 最大误差=%.6f rad", max_error);
    }

    return all_reached;
}

bool ArmcontrolInterface::isMovejpReached(const std::vector<float> &target_end_pose,
                                          double position_tolerance,
                                          double orientation_tolerance)
{
    if (target_end_pose.size() != 6)
    {
        RCLCPP_WARN(this->get_logger(), "目标末端位姿向量大小错误: %zu", target_end_pose.size());
        return false;
    }

    std::lock_guard<std::mutex> lock(status_mutex_);

    double position_error = 0.0;
    for (size_t i = 0; i < 3; ++i)
    {
        double target = static_cast<double>(target_end_pose[i]);
        double current = ArmStatus.end_pos[i];
        double error = std::abs(current - target);
        position_error += error * error;
    }
    position_error = std::sqrt(position_error);

    double orientation_error = 0.0;
    for (size_t i = 3; i < 6; ++i)
    {
        double target = static_cast<double>(target_end_pose[i]);
        double current = ArmStatus.end_pos[i];
        double error = std::abs(current - target);
        orientation_error += error * error;
    }
    orientation_error = std::sqrt(orientation_error);

    bool position_reached = (position_error <= position_tolerance);
    bool orientation_reached = (orientation_error <= orientation_tolerance);

    return position_reached && orientation_reached;
}
