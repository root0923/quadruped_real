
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

        timer_ = this->create_wall_timer(
            std::chrono::milliseconds(static_cast<int>(publish_interval_sec_ * 1000)),
            std::bind(&ArmcontrolInterface::timerPublishCallback, this)
        );

        {
            std::lock_guard<std::mutex> lock(target_mutex_);
            target_cmd_.mode = 4;
            target_cmd_.gripper = 5.0;
            target_cmd_.header.frame_id = "base_link";
            current_gripper_target_ = 5.0;

            for (int i = 0; i < 6; ++i) {
                target_cmd_.end_pos[i] = 0.0;
            }
        }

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
        RCLCPP_INFO(this->get_logger(), "Multi-threaded executor stopped");
    });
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

void ArmcontrolInterface::timerPublishCallback()
{
    auto message = arx5_arm_msg::msg::RobotCmd();

    message.header.stamp = this->now();
    message.header.frame_id = "base_link";

    {
        std::lock_guard<std::mutex> lock(target_mutex_);

        message.mode = target_cmd_.mode;
        message.end_pos = target_cmd_.end_pos;
        message.gripper = target_cmd_.gripper;
    }

    robot_cmd_publisher_->publish(message);

    RCLCPP_INFO(this->get_logger(),
                "发布指令: mode=%d, gripper=%.2f, end_pos=[%.2f, %.2f, %.2f, %.2f, %.2f, %.2f]",
                message.mode, message.gripper,
                message.end_pos[0], message.end_pos[1], message.end_pos[2],
                message.end_pos[3], message.end_pos[4], message.end_pos[5]);
}

void ArmcontrolInterface::setGripper(double position)
{

    if (position < 0 || position > 5)
    {
        RCLCPP_ERROR(this->get_logger(),
                     "夹爪位置超出范围: %f, 应为0-5", position);
        return;
    }

    {
        std::lock_guard<std::mutex> lock(target_mutex_);
        target_cmd_.mode = 4;
        target_cmd_.gripper = position;
        current_gripper_target_ = position;
    }

    auto message = arx5_arm_msg::msg::RobotCmd();
    message.header.stamp = this->now();
    message.header.frame_id = "base_link";
    message.mode = 4;
    message.gripper = position;

    {
        std::lock_guard<std::mutex> lock(target_mutex_);
        message.end_pos = target_cmd_.end_pos;
    }

    robot_cmd_publisher_->publish(message);

    RCLCPP_INFO(this->get_logger(), "夹爪目标值: %.2f", position);
}

void ArmcontrolInterface::setEndEffectorPose(const std::vector<float>& end_pose)
{

    if (end_pose.size() != 6)
    {
        RCLCPP_ERROR(this->get_logger(),
                     "末端位姿数据长度应为6，实际为%zu", end_pose.size());
        return;
    }

    {
        std::lock_guard<std::mutex> lock(target_mutex_);
        target_cmd_.mode = 4;
        for (size_t i = 0; i < 6; ++i)
        {
            target_cmd_.end_pos[i] = static_cast<double>(end_pose[i]);
        }
    }

    auto message = arx5_arm_msg::msg::RobotCmd();
    message.header.stamp = this->now();
    message.header.frame_id = "base_link";
    message.mode = 4;

    for (size_t i = 0; i < 6; ++i)
    {
        message.end_pos[i] = static_cast<double>(end_pose[i]);
    }

    {
        std::lock_guard<std::mutex> lock(target_mutex_);
        message.gripper = target_cmd_.gripper;
    }

    robot_cmd_publisher_->publish(message);

    RCLCPP_INFO(this->get_logger(),
                "收到目标位姿: [%.2f, %.2f, %.2f, %.2f, %.2f, %.2f]",
                end_pose[0], end_pose[1], end_pose[2],
                end_pose[3], end_pose[4], end_pose[5]);
}

double ArmcontrolInterface::getTargetGripper() const
{
    std::lock_guard<std::mutex> lock(target_mutex_);
    return target_cmd_.gripper;
}

std::array<double, 6> ArmcontrolInterface::getTargetEndPose() const
{
    std::lock_guard<std::mutex> lock(target_mutex_);
    std::array<double, 6> result;
    for (int i = 0; i < 6; ++i) {
        result[i] = target_cmd_.end_pos[i];
    }
    return result;
}
