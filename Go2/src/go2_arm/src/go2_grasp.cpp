/*
* 2026无人系统具身智能算法挑战赛 专用代码
* 版权所有 (c) 2026 无人系统具身智能算法挑战赛组委会
*
* 本源码仅限本赛事参赛团队在比赛过程中使用，
* 禁止任何形式的商业用途、非授权传播或用于其他非比赛场景。
*
* 依照 GNU 通用公共许可证（GPL）条款授权：
* 参赛者可基于赛事目的对源码进行修改和扩展，
* 但修改后的代码仍受限于本声明的约束条款。
*
* 本源码按"现状"提供，组委会不承担任何明示或暗示的担保责任，
* 包括但不限于适销性或特定用途适用性的担保。
*
*/
// 抓取动作序列：Approach → Descent → 闭合夹爪 → 回位（ROS2 Foxy）。
// 指令走官方链路的入口：/arm/target_pose [x,y,z,roll,pitch,yaw] 和 /arm/target_gripper（0~5 刻度），
// 由官方 visual_grasp → robot_cmd_interpolation_node（限速）→ X5Controller 执行。
// 订阅 /arm_end_pose_quaternion [x,y,z,qx,qy,qz,qw]、/gripper/target（开口宽度，米）、/arm_status；
// 提供 /go2_arm/go_home 服务；发布 /pick_place_result、/cpp_execution_log。
// 位姿全部在方舟自报坐标系下，IK 和轨迹由方舟完成。
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <std_msgs/msg/float32_multi_array.hpp>
#include <std_msgs/msg/float32.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <arx5_arm_msg/msg/robot_status.hpp>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <vector>

using arx5_arm_msg::msg::RobotStatus;
using std_msgs::msg::Bool;
using std_msgs::msg::Float32;
using std_msgs::msg::Float32MultiArray;
using std_msgs::msg::Float64MultiArray;
using std_msgs::msg::String;
using Trigger = std_srvs::srv::Trigger;

namespace
{
constexpr double kHalfPi = 1.5707963267948966;

using EndPos = std::array<double, 6>;   // x y z roll pitch yaw（方舟坐标系）

double positionDistance(const EndPos &a, const EndPos &b)
{
    return std::sqrt(std::pow(a[0] - b[0], 2) + std::pow(a[1] - b[1], 2) + std::pow(a[2] - b[2], 2));
}

// R = Rz(yaw)·Ry(pitch)·Rx(roll)，与 modules/ros2/poses.py 的 matrix_to_xyzrpy 相同
EndPos toEndPos(const std::vector<double> &xyzq)
{
    const double x = xyzq[3], y = xyzq[4], z = xyzq[5], w = xyzq[6];
    const double n = std::sqrt(x * x + y * y + z * z + w * w);
    if (!(n > 1e-9)) {
        throw std::runtime_error("目标位姿的四元数模长为 0");
    }
    const double qx = x / n, qy = y / n, qz = z / n, qw = w / n;
    const double pitch = -std::asin(std::clamp(2.0 * (qx * qz - qy * qw), -1.0, 1.0));
    double roll = 0.0, yaw = 0.0;
    if (std::abs(pitch) < kHalfPi - 1e-9) {
        roll = std::atan2(2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy));
        yaw = std::atan2(2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qy * qy + qz * qz));
    } else {
        // 俯仰 ±90° 万向锁：roll 取 0，全部转角并到 yaw（-R[0,1], R[1,1]）
        yaw = std::atan2(-2.0 * (qx * qy - qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz));
    }
    return {xyzq[0], xyzq[1], xyzq[2], roll, pitch, yaw};
}
}   // namespace

class PickAndPlaceNode : public rclcpp::Node
{
public:
    PickAndPlaceNode() : Node("pick_and_place_node")
    {
        position_tolerance_ = declare_parameter("position_tolerance", 0.02);
        descent_tolerance_ = declare_parameter("descent_tolerance", 0.02);
        home_tolerance_ = declare_parameter("home_tolerance", 0.05);
        wait_timeout_sec_ = declare_parameter("wait_timeout_sec", 15.0);
        goal_republish_hz_ = declare_parameter("goal_republish_hz", 2.0);
        idle_republish_hz_ = declare_parameter("idle_republish_hz", 10.0);
        duplicate_target_tol_ = declare_parameter("duplicate_target_tol", 0.01);
        duplicate_holdoff_sec_ = declare_parameter("duplicate_holdoff_sec", 1.0);
        approach_height_ = declare_parameter("approach_height", 0.10);

        const auto home = declare_parameter<std::vector<double>>("home_pose", std::vector<double>{});
        if (home.size() != 6) {
            throw std::runtime_error(
                "缺少参数 home_pose（[x, y, z, roll, pitch, yaw]）：把臂摆到 Home 位后读一次 /arm_status 的 end_pos，"
                "填进 go2_arm/config/go_arm.yaml 的 pick_and_place_node.home_pose");
        }
        std::copy(home.begin(), home.end(), home_.begin());

        const auto stow = declare_parameter<std::vector<double>>("stow_pose", std::vector<double>{});
        if (stow.size() == 6) {
            std::copy(stow.begin(), stow.end(), stow_.begin());
            has_stow_ = true;
        } else if (!stow.empty()) {
            throw std::runtime_error("stow_pose 要么留空（抓完回 Home），要么是 6 个数 [x, y, z, roll, pitch, yaw]");
        }

        gripper_max_width_ = declare_parameter("gripper_max_width", 0.06);
        gripper_open_cmd_ = declare_parameter("gripper_open_cmd", 5.0);
        gripper_close_cmd_ = declare_parameter("gripper_close_cmd", 1.4);
        gripper_open_width_ = declare_parameter("gripper_open_width", gripper_max_width_);
        gripper_close_width_ = declare_parameter("gripper_close_width", 0.0);
        grip_cmd_ = gripper_open_cmd_;

        if (!(idle_republish_hz_ > 0.0)) {
            throw std::runtime_error("idle_republish_hz 必须大于 0");
        }

        const std::string pose_topic = declare_parameter("arm_target_pose_topic", "/arm/target_pose");
        const std::string gripper_topic = declare_parameter("arm_gripper_topic", "/arm/target_gripper");
        status_topic_ = declare_parameter("arm_status_topic", "/arm_status");

        // 回 Home 服务要阻塞等到位，放独立的回调组，反馈订阅才不会被它堵住
        srv_group_ = this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);

        pose_pub_ = create_publisher<Float32MultiArray>(pose_topic, 10);
        grip_pub_ = create_publisher<Float32>(gripper_topic, 10);
        log_pub_ = create_publisher<String>("/cpp_execution_log", 10);
        result_pub_ = create_publisher<Bool>("/pick_place_result", rclcpp::QoS(1).transient_local());

        status_sub_ = create_subscription<RobotStatus>(
            status_topic_, 10,
            [this](RobotStatus::SharedPtr msg) {
                std::lock_guard<std::mutex> lock(mtx_);
                for (int i = 0; i < 6; ++i) cur_[i] = msg->end_pos[i];
                got_pose_ = true;
            });
        obj_sub_ = create_subscription<Float64MultiArray>(
            "/arm_end_pose_quaternion", 10,
            [this](Float64MultiArray::SharedPtr msg) { targetCallback(msg); });
        grip_sub_ = create_subscription<Float32>(
            "/gripper/target", 10,
            [this](Float32::SharedPtr msg) { setGripper(static_cast<float>(msg->data)); });

        home_srv_ = create_service<Trigger>(
            "/go2_arm/go_home",
            [this](Trigger::Request::SharedPtr, Trigger::Response::SharedPtr res) { goHome(*res); },
            rmw_qos_profile_services_default, srv_group_);

        idle_timer_ = create_wall_timer(
            std::chrono::duration<double>(1.0 / idle_republish_hz_), [this]() { idleRepublish(); });

        RCLCPP_INFO(get_logger(), "等待方舟控制器反馈 %s ...", status_topic_.c_str());
    }

    bool busy() const { return busy_; }

    // 构造并开始 spin 之后调用：钉住当前位姿 → 张开夹爪 → 回 Home → 等到位
    void start()
    {
        const auto deadline = std::chrono::steady_clock::now() +
                              std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                  std::chrono::duration<double>(wait_timeout_sec_));
        // 没有反馈就不知道臂在哪，不动臂
        while (rclcpp::ok() && !got_pose_ && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        if (!got_pose_) {
            RCLCPP_ERROR(get_logger(),
                         "没有收到方舟控制器反馈 %s，go2_grasp 不会驱动机械臂。"
                         "请确认 X5Controller 已启动、arm_status_topic 参数与它一致",
                         status_topic_.c_str());
            return;
        }

        // 官方 visual_grasp 启动后先发目标为原点的指令，所以一拿到反馈就把当前位置钉住
        EndPos hold;
        {
            std::lock_guard<std::mutex> lock(mtx_);
            hold = cur_;
        }
        publishPose(hold, "启动 → 钉住当前位姿");
        std::this_thread::sleep_for(std::chrono::seconds(1));
        logExecution("PickAndPlaceNode 初始化完成");
        setGripper(static_cast<float>(gripper_open_width_));
        RCLCPP_INFO(get_logger(), "初始化完成，夹爪张开 %.2f cm", grip_width_ * 100);

        publishPose(home_, "启动 → 回到 Home");
        waitForPosition(home_, position_tolerance_, wait_timeout_sec_, goal_republish_hz_);
    }

private:
    void sendPose(const EndPos &end)
    {
        Float32MultiArray msg;
        msg.data.assign(end.begin(), end.end());
        pose_pub_->publish(msg);
    }

    void sendGripper()
    {
        Float32 msg;
        msg.data = static_cast<float>(grip_cmd_.load());
        grip_pub_->publish(msg);
    }

    void setGripper(float width)
    {
        {
            std::lock_guard<std::mutex> lock(mtx_);
            if (!got_pose_ && !have_target_) {
                RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                                     "还没收到方舟控制器反馈，忽略夹爪指令");
                return;
            }
        }
        width = std::clamp(width, 0.0f, static_cast<float>(gripper_max_width_));
        grip_width_ = width;
        const double ratio = (gripper_max_width_ > 0.0) ? width / gripper_max_width_ : 0.0;
        grip_cmd_ = gripper_close_cmd_ + (gripper_open_cmd_ - gripper_close_cmd_) * ratio;
        sendGripper();
    }

    // 空闲时持续重申当前目标：官方 visual_grasp 每次启动都会先发原点目标，靠这里把它盖掉
    void idleRepublish()
    {
        EndPos target;
        bool send = false;
        {
            std::lock_guard<std::mutex> lock(mtx_);
            send = have_target_ && !busy_;
            target = last_target_;
        }
        if (send) sendPose(target);
    }

    void targetCallback(const Float64MultiArray::SharedPtr msg)
    {
        if (msg->data.size() < 7) return;

        EndPos target;
        try {
            target = toEndPos(msg->data);
        } catch (const std::exception &e) {
            RCLCPP_WARN(get_logger(), "忽略无效目标: %s", e.what());
            return;
        }

        {
            std::lock_guard<std::mutex> lock(mtx_);
            if (!got_pose_) {
                RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000,
                                     "还没收到方舟控制器反馈，忽略抓取目标");
                return;
            }
            if (busy_) {
                queued_target_ = target;
                has_queued_ = true;
                RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 1000,
                                     "抓取流程仍在执行，新目标已排队");
                return;
            }

            if (have_target_) {
                const double dt = std::chrono::duration<double>(
                                      std::chrono::steady_clock::now() - last_target_time_).count();
                if (dt < duplicate_holdoff_sec_ && positionDistance(last_target_, target) <= duplicate_target_tol_) {
                    RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 1000, "检测到重复抓取目标，已忽略");
                    return;
                }
            }

            last_target_ = target;
            have_target_ = true;
            last_target_time_ = std::chrono::steady_clock::now();
            busy_ = true;
        }

        std::thread(&PickAndPlaceNode::doPick, this, target).detach();
    }

    void publishPose(const EndPos &end, const std::string &tag)
    {
        {
            std::lock_guard<std::mutex> lock(mtx_);
            last_target_ = end;
            have_target_ = true;
        }
        sendPose(end);
        char msg[256];
        snprintf(msg, sizeof(msg), "%s → [x=%.3f, y=%.3f, z=%.3f, rpy=%.2f, %.2f, %.2f]", tag.c_str(),
                 end[0], end[1], end[2], end[3], end[4], end[5]);
        RCLCPP_INFO(get_logger(), "%s", msg);
        logExecution(msg);
    }

    bool waitForPosition(const EndPos &target, double tol, double timeout, double resend_hz)
    {
        const auto start = std::chrono::steady_clock::now();
        auto last_pub = start - std::chrono::hours(1);
        const double resend_period = (resend_hz > 0.0) ? (1.0 / resend_hz) : 0.5;

        while (rclcpp::ok()) {
            {
                std::lock_guard<std::mutex> lock(mtx_);
                if (positionDistance(cur_, target) <= tol) return true;
            }

            const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            if (elapsed > timeout) {
                std::lock_guard<std::mutex> lock(mtx_);
                RCLCPP_WARN(get_logger(),
                            "等待末端到位超时：timeout=%.2f s tol=%.3f m cur=[%.3f %.3f %.3f] dist=%.3f m",
                            timeout, tol, cur_[0], cur_[1], cur_[2], positionDistance(cur_, target));
                return false;
            }

            if (resend_hz > 0.0 &&
                std::chrono::duration<double>(std::chrono::steady_clock::now() - last_pub).count() >= resend_period) {
                sendPose(target);
                last_pub = std::chrono::steady_clock::now();
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        return false;
    }

    // 拍照前视觉节点调用：回 Home（不改夹爪），到位后才返回
    void goHome(Trigger::Response &res)
    {
        if (busy_.exchange(true)) {
            res.success = false;
            res.message = "抓取流程执行中，不能回 Home";
            return;
        }
        bool ok = false;
        if (!got_pose_) {
            res.message = "没有收到方舟控制器反馈";
        } else {
            publishPose(home_, "go_home → Home");
            ok = waitForPosition(home_, home_tolerance_, wait_timeout_sec_, goal_republish_hz_);
            res.message = ok ? "已到 Home" : "回 Home 超时";
        }
        RCLCPP_INFO(get_logger(), "go_home: %s", res.message.c_str());
        res.success = ok;
        finishBusy();
    }

    // 忙碌结束：有排队目标就移交，否则清忙标志
    void finishBusy()
    {
        EndPos next;
        bool have_next = false;
        {
            std::lock_guard<std::mutex> lock(mtx_);
            if (has_queued_) {
                next = queued_target_;
                has_queued_ = false;
                busy_ = true;      // 直接移交，无丢目标窗口
                have_next = true;
            } else {
                busy_ = false;
            }
        }
        if (have_next) {
            logExecution("接续执行排队的新抓取目标");
            std::thread(&PickAndPlaceNode::doPick, this, next).detach();
        }
    }

    void doPick(EndPos target)
    {
        bool ok = true;
        logExecution("========== 开始抓取执行 ==========");

        logExecution("阶段 2/4: 移动到 Approach 点（接近）");
        EndPos approach = target;
        approach[2] += approach_height_;
        publishPose(approach, "Approach");
        ok = ok && waitForPosition(approach, position_tolerance_, wait_timeout_sec_, goal_republish_hz_);
        if (!ok) logExecution("错误: 移动到 Approach 点失败");

        if (ok) {
            logExecution("阶段 3/4: 下降到目标点（Descent）");
            const auto t_pub_wall = std::chrono::steady_clock::now();
            publishPose(target, "Descent");
            ok = ok && waitForPosition(target, descent_tolerance_, wait_timeout_sec_, goal_republish_hz_);
            if (!ok) logExecution("错误: 下降到目标点失败");
            else {
                char tmsg[160];
                snprintf(tmsg, sizeof(tmsg), "[计时] Descent 发出→到达容差: %.2fs",
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pub_wall).count());
                logExecution(tmsg);
            }
        }

        if (ok) {
            logExecution(has_stow_ ? "阶段 4/4: 闭合夹爪并回位" : "阶段 4/4: 闭合夹爪并返回 Home");

            // 下降容差与常规段一致，闭爪前等待完全到位
            std::this_thread::sleep_for(std::chrono::milliseconds(800));

            char gripper_msg[128];
            snprintf(gripper_msg, sizeof(gripper_msg), "夹爪闭合: %.3f cm", gripper_close_width_ * 100);
            logExecution(gripper_msg);
            setGripper(static_cast<float>(gripper_close_width_));

            const EndPos &retreat = has_stow_ ? stow_ : home_;
            publishPose(retreat, has_stow_ ? "抓取后 → 回位" : "抓取后 → Home");
            ok = ok && waitForPosition(retreat, home_tolerance_, wait_timeout_sec_, goal_republish_hz_);
            if (!ok) logExecution(has_stow_ ? "错误: 回位失败" : "错误: 返回 Home 点失败");
        }

        Bool res;
        res.data = ok;
        result_pub_->publish(res);

        if (ok) {
            RCLCPP_INFO(get_logger(), "抓取流程完成");
            logExecution("========== 抓取执行成功 ==========");
        } else {
            RCLCPP_WARN(get_logger(), "抓取流程未完成，已提前结束");
            logExecution("========== 抓取执行失败 ==========");
        }

        finishBusy();
    }

    std::string getTimestamp()
    {
        const auto now_tp = std::chrono::system_clock::now();
        const std::time_t t = std::chrono::system_clock::to_time_t(now_tp);
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            now_tp.time_since_epoch()) % 1000;
        std::stringstream ss;
        ss << std::put_time(std::localtime(&t), "%Y-%m-%d %H:%M:%S")
           << '.' << std::setfill('0') << std::setw(3) << ms.count();
        return ss.str();
    }

    void logExecution(const std::string &message)
    {
        String msg;
        msg.data = "[" + getTimestamp() + "] " + message;
        log_pub_->publish(msg);
        RCLCPP_INFO(get_logger(), "%s", message.c_str());
    }

    rclcpp::Publisher<Float32MultiArray>::SharedPtr pose_pub_;
    rclcpp::Publisher<Float32>::SharedPtr grip_pub_;
    rclcpp::Publisher<Bool>::SharedPtr result_pub_;
    rclcpp::Publisher<String>::SharedPtr log_pub_;
    rclcpp::Subscription<RobotStatus>::SharedPtr status_sub_;
    rclcpp::Subscription<Float64MultiArray>::SharedPtr obj_sub_;
    rclcpp::Subscription<Float32>::SharedPtr grip_sub_;
    rclcpp::Service<Trigger>::SharedPtr home_srv_;
    rclcpp::TimerBase::SharedPtr idle_timer_;
    rclcpp::CallbackGroup::SharedPtr srv_group_;

    std::mutex mtx_;
    EndPos cur_{}, last_target_{}, queued_target_{};
    EndPos home_{}, stow_{};
    bool has_stow_ = false;
    std::string status_topic_;
    std::atomic<bool> got_pose_{false};
    bool have_target_{false};
    bool has_queued_{false};
    std::atomic<bool> busy_{false};
    std::chrono::steady_clock::time_point last_target_time_{};

    std::atomic<float> grip_width_{0.06f};
    std::atomic<double> grip_cmd_{5.0};
    double gripper_max_width_ = 0.06, gripper_open_cmd_ = 5.0, gripper_close_cmd_ = 1.4;
    double gripper_open_width_ = 0.06, gripper_close_width_ = 0.0;

    double position_tolerance_ = 0.02;
    double descent_tolerance_ = 0.02;
    double home_tolerance_ = 0.05;
    double wait_timeout_sec_ = 15.0;
    double goal_republish_hz_ = 2.0;
    double idle_republish_hz_ = 10.0;
    double duplicate_target_tol_ = 0.01;
    double duplicate_holdoff_sec_ = 1.0;
    double approach_height_ = 0.10;
};

int main(int argc, char **argv)
{
    setlocale(LC_ALL, "");
    rclcpp::init(argc, argv);
    std::shared_ptr<PickAndPlaceNode> node;
    try {
        node = std::make_shared<PickAndPlaceNode>();
    } catch (const std::exception &e) {
        RCLCPP_FATAL(rclcpp::get_logger("go2_grasp"), "%s", e.what());
        rclcpp::shutdown();
        return 1;
    }
    // 回 Home 要用控制器反馈判断到位，所以先让回调跑起来再初始化
    rclcpp::executors::MultiThreadedExecutor executor;
    executor.add_node(node);
    std::thread spinner([&]() {
        try {
            executor.spin();
        } catch (const std::exception &e) {
            RCLCPP_FATAL(rclcpp::get_logger("go2_grasp"), "spin 异常退出: %s", e.what());
        }
    });
    node->start();
    spinner.join();
    rclcpp::shutdown();
    // 等抓取线程退出，避免它还在用已析构的节点
    for (int i = 0; i < 300 && node->busy(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    return 0;
}
