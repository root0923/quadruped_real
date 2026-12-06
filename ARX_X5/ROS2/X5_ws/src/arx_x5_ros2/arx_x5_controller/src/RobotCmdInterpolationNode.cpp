#include "arx_x5_controller/RobotCmdInterpolationNode.hpp"
#include <algorithm>
#include <iostream>
#include <cmath>
#include <chrono>
#include <thread>
#include <csignal>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/float32_multi_array.hpp>
#include <memory>

namespace arx::x5 {

namespace {

constexpr std::array<double, 6> kJointMaxVel = {0.5, 0.5, 0.5, 0.5, 0.5, 0.5};
constexpr std::array<double, 6> kCartMaxVel  = {0.15, 0.15, 0.15,
                                                0.6,  0.6,  0.6};

constexpr double kAccelShape = 2.0;

constexpr double kEpsD = 1e-3;

constexpr double kNominalDt = 0.01;

constexpr double kTwoPi = 6.283185307179586476925286766559;

}

static std::shared_ptr<RobotCmdInterpolationNode> node_ptr;

void signalHandler(int signum) {
    if (signum == SIGINT && node_ptr) {
        RCLCPP_INFO(rclcpp::get_logger("signal_handler"), "接收到退出信号，延迟500ms并发送mode=3指令...");

        arx5_arm_msg::msg::RobotCmd cmd;
        cmd.mode = 3;
        node_ptr->publishMode3(cmd);

        std::this_thread::sleep_for(std::chrono::milliseconds(500));

        rclcpp::shutdown();
        exit(signum);
    }
}

RobotCmdInterpolationNode::RobotCmdInterpolationNode()
    : Node("robot_cmd_interpolation_node"),
      setpoint_{0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
      u_(0.0),
      last_tick_(std::chrono::steady_clock::now()),
      last_mode_(0),
      has_command_(false),
      has_status_(false),
      tracking_(false),
      current_joint_pos_{0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
      current_cartesian_pos_{0.0, 0.0, 0.0, 0.0, 0.0, 0.0} {

    std::signal(SIGINT, signalHandler);

    cmd_publisher_ = this->create_publisher<arx5_arm_msg::msg::RobotCmd>("arm_cmd", 10);

    end_pose_pub_ = this->create_publisher<std_msgs::msg::Float32MultiArray>("/end_effector/pose", 10);

    cmd_li_subscriber_ = this->create_subscription<arx5_arm_msg::msg::RobotCmd>(
        "arm_cmd_li",
        10,
        std::bind(&RobotCmdInterpolationNode::Cmd2Callback, this, std::placeholders::_1)
    );

    robot_status_sub_ = this->create_subscription<arx5_arm_msg::msg::RobotStatus>(
        "arm_status",
        10,
        std::bind(&RobotCmdInterpolationNode::RobotStatusCallback, this, std::placeholders::_1)
    );

    timer_ = this->create_wall_timer(
        std::chrono::milliseconds(10),
        std::bind(&RobotCmdInterpolationNode::timerCallback, this)
    );

    RCLCPP_INFO(this->get_logger(), "RobotCmdInterpolationNode initialized");
    RCLCPP_INFO(this->get_logger(),
                "关节速度上限 %.3f rad/s，末端 %.3f m/s / %.3f rad/s，加速时间常数 %.2f s",
                kJointMaxVel[0], kCartMaxVel[0], kCartMaxVel[3], 1.0 / kAccelShape);
}

void RobotCmdInterpolationNode::publishMode3(const arx5_arm_msg::msg::RobotCmd& cmd) {
    if (cmd_publisher_) {
        cmd_publisher_->publish(cmd);
    }
}

void RobotCmdInterpolationNode::RobotStatusCallback(const arx5_arm_msg::msg::RobotStatus::SharedPtr msg) {

    for (int i = 0; i < 6; ++i) {
        current_joint_pos_[i] = msg->joint_pos[i];
    }

    for (int i = 0; i < 6; ++i) {
        current_cartesian_pos_[i] = msg->end_pos[i];
    }
    has_status_ = true;

    static std::array<double, 6> last_published_pose{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    bool pose_changed = false;
    for (int i = 0; i < 6; ++i) {
        if (fabs(current_cartesian_pos_[i] - last_published_pose[i]) > 1e-6) {
            pose_changed = true;
            break;
        }
    }
    if (pose_changed) {
        std_msgs::msg::Float32MultiArray pose_msg;
        pose_msg.data.resize(6);
        for (int i = 0; i < 6; ++i) {
            pose_msg.data[i] = static_cast<float>(current_cartesian_pos_[i]);
        }
        end_pose_pub_->publish(pose_msg);

        last_published_pose = current_cartesian_pos_;
        RCLCPP_DEBUG(this->get_logger(), "发布末端位姿（欧拉角）: x=%.3f, y=%.3f, z=%.3f",
                     current_cartesian_pos_[0], current_cartesian_pos_[1], current_cartesian_pos_[2]);
    }

    RCLCPP_DEBUG(this->get_logger(),
                 "状态 模式=%d 关节=[%.3f %.3f %.3f %.3f %.3f %.3f] 末端位置=[%.3f %.3f %.3f] 末端姿态=[%.3f %.3f %.3f]",
                 last_mode_,
                 current_joint_pos_[0], current_joint_pos_[1], current_joint_pos_[2],
                 current_joint_pos_[3], current_joint_pos_[4], current_joint_pos_[5],
                 current_cartesian_pos_[0], current_cartesian_pos_[1], current_cartesian_pos_[2],
                 current_cartesian_pos_[3], current_cartesian_pos_[4], current_cartesian_pos_[5]);
}

void RobotCmdInterpolationNode::Cmd2Callback(const arx5_arm_msg::msg::RobotCmd::SharedPtr input) {
    const int mode = input->mode;

    current_input_cmd_ = *input;
    has_command_ = true;

    if (mode == last_mode_) {
        return;
    }

    tracking_ = false;
    u_ = 0.0;

    if (mode == 4 || mode == 5) {
        if (!has_status_) {

            RCLCPP_ERROR(this->get_logger(),
                         "尚未收到 arm_status，无法确定起始位置，拒绝启动轨迹跟踪（模式%d）", mode);
        } else {

            setpoint_ = (mode == 5) ? current_joint_pos_ : current_cartesian_pos_;
            tracking_ = true;
            RCLCPP_INFO(this->get_logger(), "模式%d 开始跟踪，起点取自实测位置 [%.4f %.4f %.4f %.4f %.4f %.4f]",
                        mode,
                        setpoint_[0], setpoint_[1], setpoint_[2],
                        setpoint_[3], setpoint_[4], setpoint_[5]);
        }
    }

    last_mode_ = mode;
}

void RobotCmdInterpolationNode::timerCallback() {

    const auto now = std::chrono::steady_clock::now();
    double dt = std::chrono::duration<double>(now - last_tick_).count();
    last_tick_ = now;
    if (!(dt > 0.0) || dt > 0.05) {
        dt = kNominalDt;
    }

    arx5_arm_msg::msg::RobotCmd output = current_input_cmd_;

    if ((last_mode_ == 4 || last_mode_ == 5) && tracking_) {
        const bool is_joint = (last_mode_ == 5);
        const std::array<double, 6>& v_max = is_joint ? kJointMaxVel : kCartMaxVel;
        const std::array<double, 6>& target =
            is_joint ? current_input_cmd_.joint_pos : current_input_cmd_.end_pos;

        std::array<double, 6> err{};
        for (int i = 0; i < 6; ++i) {
            double e = target[i] - setpoint_[i];
            if (!is_joint && i >= 3) {
                e = std::remainder(e, kTwoPi);
            }
            err[i] = e;
        }

        double D = 0.0;
        for (int i = 0; i < 6; ++i) {
            D = std::max(D, std::fabs(err[i]) / v_max[i]);
        }

        if (D < kEpsD) {

            for (int i = 0; i < 6; ++i) {
                setpoint_[i] += err[i];
            }
            u_ = 0.0;
        } else {

            const double brake_dist = u_ * u_ / (2.0 * kAccelShape);
            const double u_des = (D <= brake_dist) ? std::sqrt(2.0 * kAccelShape * D) : 1.0;

            const double du_max = kAccelShape * dt;
            u_ += std::max(-du_max, std::min(du_max, u_des - u_));
            u_ = std::max(0.0, std::min(1.0, u_));

            const double k = u_ / D;
            for (int i = 0; i < 6; ++i) {
                setpoint_[i] += k * err[i] * dt;
            }
        }

        if (is_joint) {
            for (int i = 0; i < 6; ++i) {
                output.joint_pos[i] = setpoint_[i];
            }
        } else {
            for (int i = 0; i < 6; ++i) {
                output.end_pos[i] = setpoint_[i];
            }
        }
    }

    if (!has_command_) {
        return;
    }

    cmd_publisher_->publish(output);
}

}

int main(int argc, char * argv[]) {
    rclcpp::init(argc, argv);
    auto node = std::make_shared<arx::x5::RobotCmdInterpolationNode>();

    arx::x5::node_ptr = node;

    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}
