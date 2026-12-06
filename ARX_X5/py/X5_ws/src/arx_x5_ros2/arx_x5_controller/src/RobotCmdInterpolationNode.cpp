#include "arx_x5_controller/RobotCmdInterpolationNode.hpp"
#include <iostream>
#include <cmath>
#include <chrono>
#include <thread>
#include <csignal>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/float32_multi_array.hpp>
#include <memory>

namespace arx::x5 {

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
      last_mode_(0),
      is_joint_moving_(false),
      is_cartesian_moving_(false),
      sim_joint_pos_start_{0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
      sim_joint_pos_end_{0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
      current_joint_pos_{0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
      sim_cartesian_start_{0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
      sim_cartesian_end_{0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
      current_cartesian_pos_{0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
      joint_move_cycles_(0),
      cartesian_move_cycles_(0)
      {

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

    std::cout << "\n=== 当前机械臂状态 ===" << std::endl;
    std::cout << "控制模式: " << last_mode_ << std::endl;

    std::cout << "关节位置(rad): ";
    for (int i = 0; i < 6; ++i) {
        std::cout << current_joint_pos_[i] << " ";
    }
    std::cout << std::endl;

    std::cout << "末端位置(m): [" << current_cartesian_pos_[0] << ", "
              << current_cartesian_pos_[1] << ", " << current_cartesian_pos_[2] << "]" << std::endl;
    std::cout << "末端姿态(rad): [" << current_cartesian_pos_[3] << ", "
              << current_cartesian_pos_[4] << ", " << current_cartesian_pos_[5] << "]" << std::endl;
    std::cout << "---------------------------" << std::endl;
}

void RobotCmdInterpolationNode::Cmd2Callback(const arx5_arm_msg::msg::RobotCmd::SharedPtr input) {
    int current_mode = input->mode;
    bool trigger_joint_move = false;
    bool trigger_cartesian_move = false;
    std::string joint_trigger_reason = "";
    std::string cartesian_trigger_reason = "";

    if (current_mode == 5) {

        if (last_mode_ != 5) {
            trigger_joint_move = true;
            joint_trigger_reason = "情况1：从其他模式切换到状态5";
        }

        else if (last_mode_ == 5) {
            for (int i = 0; i < 6; ++i) {
                if (fabs(input->joint_pos[i] - sim_joint_pos_end_[i]) > 1e-6) {
                    trigger_joint_move = true;
                    joint_trigger_reason = "情况2：状态5内关节目标位置变化";
                    break;
                }
            }
        }

        if (trigger_joint_move) {

            for (int i = 0; i < 6; ++i) {
                sim_joint_pos_start_[i] = current_joint_pos_[i];
                sim_joint_pos_end_[i] = input->joint_pos[i];
            }
            is_joint_moving_ = true;
            is_cartesian_moving_ = false;
            joint_move_cycles_ = 0;

            RCLCPP_INFO(this->get_logger(), "状态5关节运动触发！【%s】", joint_trigger_reason.c_str());
            RCLCPP_INFO(this->get_logger(), "起始位置: [%f, %f, %f, %f, %f, %f]",
                        sim_joint_pos_start_[0], sim_joint_pos_start_[1], sim_joint_pos_start_[2],
                        sim_joint_pos_start_[3], sim_joint_pos_start_[4], sim_joint_pos_start_[5]);
            RCLCPP_INFO(this->get_logger(), "目标位置: [%f, %f, %f, %f, %f, %f]",
                        sim_joint_pos_end_[0], sim_joint_pos_end_[1], sim_joint_pos_end_[2],
                        sim_joint_pos_end_[3], sim_joint_pos_end_[4], sim_joint_pos_end_[5]);
        }
    }

    if (current_mode == 4) {

        if (last_mode_ != 4) {
            trigger_cartesian_move = true;
            cartesian_trigger_reason = "情况1：从其他模式切换到状态4";
        }

        else if (last_mode_ == 4) {
            bool end_pos_changed = false;
            for (int i = 0; i < 6; ++i) {
                if (fabs(input->end_pos[i] - sim_cartesian_end_[i]) > 1e-6) {
                    end_pos_changed = true;
                    cartesian_trigger_reason = "情况2：状态4内末端目标位置变化";
                    break;
                }
            }
            if (end_pos_changed) {
                trigger_cartesian_move = true;
            }
        }

        if (trigger_cartesian_move) {

            for (int i = 0; i < 6; ++i) {
                sim_cartesian_start_[i] = current_cartesian_pos_[i];
                sim_cartesian_end_[i] = input->end_pos[i];
            }
            is_cartesian_moving_ = true;
            is_joint_moving_ = false;
            cartesian_move_cycles_ = 0;

            RCLCPP_INFO(this->get_logger(), "状态4末端运动触发！【%s】", cartesian_trigger_reason.c_str());
            RCLCPP_INFO(this->get_logger(), "起始位姿: [%f, %f, %f, %f, %f, %f]",
                        sim_cartesian_start_[0], sim_cartesian_start_[1], sim_cartesian_start_[2],
                        sim_cartesian_start_[3], sim_cartesian_start_[4], sim_cartesian_start_[5]);
            RCLCPP_INFO(this->get_logger(), "目标位姿: [%f, %f, %f, %f, %f, %f]",
                        sim_cartesian_end_[0], sim_cartesian_end_[1], sim_cartesian_end_[2],
                        sim_cartesian_end_[3], sim_cartesian_end_[4], sim_cartesian_end_[5]);
        }
    }

    if (current_mode != 4 && current_mode != 5) {
        is_joint_moving_ = false;
        is_cartesian_moving_ = false;
        joint_move_cycles_ = 0;
        cartesian_move_cycles_ = 0;
    }

    last_mode_ = current_mode;
    current_input_cmd_ = *input;
}

void RobotCmdInterpolationNode::timerCallback() {
    arx5_arm_msg::msg::RobotCmd output = current_input_cmd_;

    if (last_mode_ == 5 && is_joint_moving_) {
        bool all_joints_reached = true;

        for (int i = 0; i < 6; ++i) {
            double start = sim_joint_pos_start_[i];
            double end = sim_joint_pos_end_[i];
            double delta_total = end - start;
            double step = 0.003;
            int total_cycles = static_cast<int>(fabs(delta_total) / step);

            if (joint_move_cycles_ < total_cycles) {
                output.joint_pos[i] = start + step * joint_move_cycles_ * (delta_total > 0 ? 1 : -1);
                all_joints_reached = false;
            } else {
                output.joint_pos[i] = end;
            }
        }

        if (!all_joints_reached) {
            joint_move_cycles_++;
        } else {
            is_joint_moving_ = false;
            joint_move_cycles_ = 0;
            RCLCPP_INFO(this->get_logger(), "状态5关节运动完成！");
        }
    }

    if (last_mode_ == 4 && is_cartesian_moving_) {
        bool all_cartesian_reached = true;

        for (int i = 0; i < 6; ++i) {
            double start = sim_cartesian_start_[i];
            double end = sim_cartesian_end_[i];
            double delta_total = end - start;
            double step = (i < 3) ? 0.001 : 0.01;
            int total_cycles = static_cast<int>(fabs(delta_total) / step);

            if (cartesian_move_cycles_ < total_cycles) {
                output.end_pos[i] = start + step * cartesian_move_cycles_ * (delta_total > 0 ? 1 : -1);
                all_cartesian_reached = false;
            } else {
                output.end_pos[i] = end;
            }
        }

        if (!all_cartesian_reached) {
            cartesian_move_cycles_++;
        } else {
            is_cartesian_moving_ = false;
            cartesian_move_cycles_ = 0;
            RCLCPP_INFO(this->get_logger(), "状态4末端运动完成！");
        }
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
