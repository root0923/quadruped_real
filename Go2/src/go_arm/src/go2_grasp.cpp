
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <std_msgs/msg/float32.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/float32_multi_array.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <cmath>
#include <mutex>
#include <thread>
#include <atomic>
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <string>
#include <cstdint>

using namespace std::chrono_literals;

class PickAndPlaceNode : public rclcpp::Node
{
public:
    explicit PickAndPlaceNode();

private:

    enum class State : int {
        IDLE = 0,
        HOMING,
        DWELL,
        WAIT_TARGET,
        GRASPING,
        RETURNING
    };
    static const char* stateName(State s);

    geometry_msgs::msg::Quaternion eulerToQuaternion(double roll, double pitch, double yaw);
    std_msgs::msg::Float32MultiArray poseToArray(const geometry_msgs::msg::PoseStamped& ps);

    void endEffectorCallback(const std_msgs::msg::Float32MultiArray::SharedPtr msg);
    void arrayCallback(const std_msgs::msg::Float64MultiArray::SharedPtr msg);
    void modelOutputCallback(const std_msgs::msg::String::SharedPtr msg);

    void publishPose(const geometry_msgs::msg::PoseStamped &ps, const std::string &tag = "");
    void setGripper(float width);
    bool waitForPosition(const geometry_msgs::msg::PoseStamped &target,
                         double tol = 0.02, double timeout_sec = 50.0);
    bool doPick(const geometry_msgs::msg::PoseStamped &target,
                const geometry_msgs::msg::PoseStamped &ref);

    void runCycle();

    void holdCurrentPose();

    void requestDetection(const char *why);

    geometry_msgs::msg::PoseStamped snapshotCur();

    static double distance(const geometry_msgs::msg::PoseStamped &a,
                           const geometry_msgs::msg::PoseStamped &b);

    rclcpp::Publisher<std_msgs::msg::Float32MultiArray>::SharedPtr ee_pub_;
    rclcpp::Publisher<std_msgs::msg::Float32>::SharedPtr grip_pub_;
    rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr result_pub_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr model_pub_;

    rclcpp::Subscription<std_msgs::msg::Float32MultiArray>::SharedPtr ee_sub_;
    rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr obj_sub_;
    rclcpp::Subscription<std_msgs::msg::String>::SharedPtr model_sub_;

    geometry_msgs::msg::PoseStamped home_;
    geometry_msgs::msg::PoseStamped cur_;

    std::atomic<State> state_{State::IDLE};
    std::atomic<bool> got_pose_{false};
    std::atomic<float> grip_width_{5.0f};

    std::mutex tgt_mtx_;
    std::condition_variable tgt_cv_;
    geometry_msgs::msg::PoseStamped pending_target_;
    bool tgt_ready_{false};

    const float kOpen  = 5.0f;
    const float kClose = 1.4f;

    double dwell_sec_           = 5.0;
    double target_timeout_sec_  = 10.0;
    double request_retry_sec_   = 2.0;
    double home_timeout_sec_    = 50.0;
    double hold_wait_sec_       = 10.0;

    static constexpr const char *kInternalRequest = "twice";

    std::mutex mtx_;
};

static const auto MAKE_HOME_EULER = []{
    std::array<double, 6> home_euler;

    home_euler[0] = 0.01;
    home_euler[1] = -0.18;
    home_euler[2] = 0.19;
    home_euler[3] = 0.001;
    home_euler[4] = 1.20;
    home_euler[5] = -1.50;
    return home_euler;
}();

PickAndPlaceNode::PickAndPlaceNode() : Node("pick_and_place_node")
{

    dwell_sec_          = this->declare_parameter<double>("dwell_sec", 5.0);
    target_timeout_sec_ = this->declare_parameter<double>("target_timeout_sec", 10.0);
    request_retry_sec_  = this->declare_parameter<double>("request_retry_sec", 2.0);
    home_timeout_sec_   = this->declare_parameter<double>("home_timeout_sec", 50.0);
    hold_wait_sec_      = this->declare_parameter<double>("hold_wait_sec", 10.0);

    ee_pub_ = this->create_publisher<std_msgs::msg::Float32MultiArray>("/arm/target_pose", 10);
    grip_pub_ = this->create_publisher<std_msgs::msg::Float32>("/arm/target_gripper", 10);

    rclcpp::QoS latched_qos(1);
    latched_qos.transient_local();
    result_pub_ = this->create_publisher<std_msgs::msg::Bool>("/pick_place_result", latched_qos);

    model_pub_ = this->create_publisher<std_msgs::msg::String>("/model_output",10);

    ee_sub_ = this->create_subscription<std_msgs::msg::Float32MultiArray>(
        "/end_effector/pose", 10,
        std::bind(&PickAndPlaceNode::endEffectorCallback, this, std::placeholders::_1));

    obj_sub_ = this->create_subscription<std_msgs::msg::Float64MultiArray>(
        "/arm_end_pose_quaternion", 10,
        std::bind(&PickAndPlaceNode::arrayCallback, this, std::placeholders::_1));

    model_sub_ = this->create_subscription<std_msgs::msg::String>(
        "/model_output", 10,
        std::bind(&PickAndPlaceNode::modelOutputCallback, this, std::placeholders::_1));

    auto home_euler = MAKE_HOME_EULER;
    home_.header.frame_id = "base_link";
    home_.pose.position.x = home_euler[0];
    home_.pose.position.y = home_euler[1];
    home_.pose.position.z = home_euler[2];

    home_.pose.orientation.x = home_euler[3];
    home_.pose.orientation.y = home_euler[4];
    home_.pose.orientation.z = home_euler[5];

    home_.header.stamp = this->now();

    RCLCPP_INFO(this->get_logger(), "初始化完成；启动时不动作，等扳机");
    RCLCPP_INFO(this->get_logger(),
                "本轮 Home 位姿: [x=%.3f, y=%.3f, z=%.3f] 姿态(rpy): [%.3f, %.3f, %.3f]",
                home_.pose.position.x,
                home_.pose.position.y,
                home_.pose.position.z,
                home_.pose.orientation.x,
                home_.pose.orientation.y,
                home_.pose.orientation.z);

    std::thread(&PickAndPlaceNode::holdCurrentPose, this).detach();
}

geometry_msgs::msg::Quaternion
PickAndPlaceNode::eulerToQuaternion(double roll, double pitch, double yaw)
{
    geometry_msgs::msg::Quaternion q;

    double cr = std::cos(roll * 0.5);
    double sr = std::sin(roll * 0.5);
    double cp = std::cos(pitch * 0.5);
    double sp = std::sin(pitch * 0.5);
    double cy = std::cos(yaw * 0.5);
    double sy = std::sin(yaw * 0.5);

    q.w = cr * cp * cy + sr * sp * sy;
    q.x = sr * cp * cy - cr * sp * sy;
    q.y = cr * sp * cy + sr * cp * sy;
    q.z = cr * cp * sy - sr * sp * cy;

    return q;
}

std_msgs::msg::Float32MultiArray
PickAndPlaceNode::poseToArray(const geometry_msgs::msg::PoseStamped& ps)
{
    std_msgs::msg::Float32MultiArray msg;
    msg.data.resize(6);

    msg.data[0] = static_cast<float>(ps.pose.position.x);
    msg.data[1] = static_cast<float>(ps.pose.position.y);
    msg.data[2] = static_cast<float>(ps.pose.position.z);

    msg.data[3] = static_cast<float>(ps.pose.orientation.x);
    msg.data[4] = static_cast<float>(ps.pose.orientation.y);
    msg.data[5] = static_cast<float>(ps.pose.orientation.z);

    return msg;
}

void PickAndPlaceNode::setGripper(float width)
{

    std::cout<<"先张开夹爪 first"<<std::endl;
    width = std::clamp(width, kClose, kOpen);
    grip_width_ = width;

    std::cout<<"先张开夹爪 second"<<std::endl;
    std_msgs::msg::Float32 msg;
    msg.data = width;
    std::cout<<"先张开夹爪 third"<<msg.data<<std::endl;
    grip_pub_->publish(msg);
    grip_pub_->publish(msg);
    std::cout<<"先张开夹爪 third"<<msg.data<<std::endl;
    RCLCPP_INFO(this->get_logger(), "设置夹爪宽度: %.2f", msg.data);
}

void PickAndPlaceNode::endEffectorCallback(
    const std_msgs::msg::Float32MultiArray::SharedPtr msg)
{

    if (msg->data.size() < 6) {
        RCLCPP_WARN(this->get_logger(), "末端位姿数据长度不足6");
        return;
    }

    std::lock_guard<std::mutex> lock(mtx_);
    cur_.header.frame_id = "base_link";
    cur_.header.stamp = this->now();

    cur_.pose.position.x = msg->data[0];
    cur_.pose.position.y = msg->data[1];
    cur_.pose.position.z = msg->data[2];
    cur_.pose.orientation = eulerToQuaternion(msg->data[3],
                                              msg->data[4],
                                              msg->data[5]);

    got_pose_ = true;

    RCLCPP_DEBUG(this->get_logger(),
                 "更新当前位姿: [x=%.3f, y=%.3f, z=%.3f]",
                 cur_.pose.position.x,
                 cur_.pose.position.y,
                 cur_.pose.position.z);
}

void PickAndPlaceNode::modelOutputCallback(
    const std_msgs::msg::String::SharedPtr msg)
{
    if (msg->data == kInternalRequest) {

        RCLCPP_DEBUG(this->get_logger(), "忽略自身发出的识别请求 \"%s\"",
                     kInternalRequest);
        return;
    }

    State expected = State::IDLE;
    if (!state_.compare_exchange_strong(expected, State::HOMING)) {
        RCLCPP_WARN(this->get_logger(),
                    "收到扳机(\"%s\")，但当前状态 %s，忽略",
                    msg->data.c_str(), stateName(expected));
        return;
    }

    RCLCPP_INFO(this->get_logger(),
                "收到扳机(\"%s\") → 开始本轮：回Home → 停顿 → 抓取 → 回位",
                msg->data.c_str());
    std::thread(&PickAndPlaceNode::runCycle, this).detach();
}

void PickAndPlaceNode::arrayCallback(
    const std_msgs::msg::Float64MultiArray::SharedPtr msg)
{

    if (msg->data.size() < 7) {
        RCLCPP_WARN(this->get_logger(),
                    "目标位姿数据长度不足7: %zu", msg->data.size());
        return;
    }

    if (state_.load() != State::WAIT_TARGET) {
        RCLCPP_INFO(this->get_logger(),
                    "状态 %s 下忽略目标位姿 [x=%.3f y=%.3f z=%.3f]",
                    stateName(state_.load()),
                    msg->data[0], msg->data[1], msg->data[2]);
        return;
    }

    for (int i = 0; i < 3; ++i) {
        if (!std::isfinite(msg->data[i])) {
            RCLCPP_ERROR(this->get_logger(),
                         "目标位姿含非有限值 [%.3f %.3f %.3f]，丢弃",
                         msg->data[0], msg->data[1], msg->data[2]);
            return;
        }
    }

    geometry_msgs::msg::PoseStamped target;
    target.header.frame_id = "base_link";
    target.header.stamp = this->now();

    target.pose.position.x = msg->data[0];
    target.pose.position.y = msg->data[1];
    target.pose.position.z = msg->data[2];

    target.pose.orientation.x = msg->data[3];
    target.pose.orientation.y = msg->data[4];
    target.pose.orientation.z = msg->data[5];
    target.pose.orientation.w = 0.0;

    RCLCPP_INFO(this->get_logger(),
                "收到目标位姿: x=%.3f, y=%.3f, z=%.3f, r=%.3f, p=%.3f, y=%.3f",
                msg->data[0], msg->data[1], msg->data[2],
                msg->data[3], msg->data[4], msg->data[5]);

    {
        std::lock_guard<std::mutex> lock(tgt_mtx_);
        pending_target_ = target;
        tgt_ready_ = true;
    }
    tgt_cv_.notify_all();
}

void PickAndPlaceNode::publishPose(const geometry_msgs::msg::PoseStamped &ps,
                                   const std::string &tag)
{
    auto arr = poseToArray(ps);
    arr.data[0] = ps.pose.position.x;
    arr.data[1] = ps.pose.position.y;
    arr.data[2] = ps.pose.position.z;
    arr.data[3] = ps.pose.orientation.x;
    arr.data[4] = ps.pose.orientation.y;
    arr.data[5] = ps.pose.orientation.z;
    ee_pub_->publish(arr);

    if (!tag.empty()) {
        RCLCPP_INFO(this->get_logger(),
                    "%s → xxxxxxxxxxxxxxxx[x=%.3f, y=%.3f, z=%.3f,r=%.3f, p=%.3f, y=%.3f]",
                    tag.c_str(),
                    arr.data[0],arr.data[1],arr.data[2],arr.data[3],arr.data[4],arr.data[5]
                    );
    }
}

double PickAndPlaceNode::distance(const geometry_msgs::msg::PoseStamped &a,
                                  const geometry_msgs::msg::PoseStamped &b)
{
    double dx = a.pose.position.x - b.pose.position.x;
    double dy = a.pose.position.y - b.pose.position.y;
    double dz = a.pose.position.z - b.pose.position.z;
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

bool PickAndPlaceNode::waitForPosition(const geometry_msgs::msg::PoseStamped &target,
                                       double tol,
                                       double timeout_sec)
{
    auto start = this->now();
    rclcpp::Rate rate(50);

    while (rclcpp::ok()) {
        if ((this->now() - start).seconds() > timeout_sec) {
            RCLCPP_WARN(this->get_logger(),
                        "等待位置超时 (%.1fs): 目标 [x=%.3f, y=%.3f, z=%.3f]",
                        timeout_sec,
                        target.pose.position.x,
                        target.pose.position.y,
                        target.pose.position.z);
            return false;
        }

        {
            std::lock_guard<std::mutex> lock(mtx_);
            if (got_pose_ && distance(cur_, target) <= tol) {
                RCLCPP_INFO(this->get_logger(),
                            "到达目标位置，距离: %.3f",
                            distance(cur_, target));
                return true;
            }
        }

        auto retry = target;
        retry.header.stamp = this->now();
        publishPose(retry, "");
        rate.sleep();
    }

    return false;
}

const char* PickAndPlaceNode::stateName(State s)
{
    switch (s) {
        case State::IDLE:        return "IDLE";
        case State::HOMING:      return "HOMING";
        case State::DWELL:       return "DWELL";
        case State::WAIT_TARGET: return "WAIT_TARGET";
        case State::GRASPING:    return "GRASPING";
        case State::RETURNING:   return "RETURNING";
    }
    return "?";
}

geometry_msgs::msg::PoseStamped PickAndPlaceNode::snapshotCur()
{
    std::lock_guard<std::mutex> lock(mtx_);
    return cur_;
}

void PickAndPlaceNode::requestDetection(const char *why)
{
    std_msgs::msg::String msg;
    msg.data = kInternalRequest;
    model_pub_->publish(msg);
    RCLCPP_INFO(this->get_logger(), "%s：已发出识别请求", why);
}

void PickAndPlaceNode::holdCurrentPose()
{
    const auto t0 = this->now();
    while (rclcpp::ok() && !got_pose_.load() &&
           (this->now() - t0).seconds() < hold_wait_sec_) {
        rclcpp::sleep_for(std::chrono::milliseconds(100));
    }
    if (!rclcpp::ok()) {
        return;
    }
    if (!got_pose_.load()) {
        RCLCPP_WARN(this->get_logger(),
                    "%.0fs 内没收到 /end_effector/pose，无法钉住姿态，未下发任何指令。"
                    "检查 X5Controller 是否在跑",
                    hold_wait_sec_);
        return;
    }

    auto hold = snapshotCur();
    hold.header.stamp = this->now();
    publishPose(hold, "启动 → 钉住当前姿态");

    if (std::isfinite(hold.pose.position.x) &&
        std::isfinite(hold.pose.position.y) &&
        std::isfinite(hold.pose.position.z)) {
        RCLCPP_INFO(this->get_logger(),
                    "机械臂保持当前姿态 [x=%.3f y=%.3f z=%.3f]，等待扳机："
                    "回 Home → 停顿 %.1fs → 抓取 → 回位",
                    hold.pose.position.x, hold.pose.position.y, hold.pose.position.z,
                    dwell_sec_);
    } else {
        RCLCPP_ERROR(this->get_logger(),
                     "实测位姿含非有限值，钉住姿态可能无效，请检查手臂链路");
    }
}

void PickAndPlaceNode::runCycle()
{
    try {
        if (!got_pose_.load()) {
            RCLCPP_ERROR(this->get_logger(),
                         "还没有实测位姿，无法确认起点，本轮中止");
            state_ = State::IDLE;
            return;
        }

        home_.header.stamp = this->now();
        publishPose(home_, "抓取前 → Home");
        setGripper(kOpen);
        if (!waitForPosition(home_, 0.02, home_timeout_sec_)) {
            RCLCPP_ERROR(this->get_logger(),
                         "回 Home 失败/超时，本轮中止（机械臂保持当前位置）");
            state_ = State::IDLE;
            return;
        }

        state_ = State::DWELL;
        RCLCPP_INFO(this->get_logger(),
                    "已到 Home，停顿 %.2f s 等待识别稳定", dwell_sec_);
        const int n = std::max(1, static_cast<int>(dwell_sec_ * 10.0));
        for (int i = 0; i < n && rclcpp::ok(); ++i) {
            auto h = home_;
            h.header.stamp = this->now();
            publishPose(h, "");
            rclcpp::sleep_for(std::chrono::milliseconds(100));
        }
        if (!rclcpp::ok()) {
            state_ = State::IDLE;
            return;
        }

        const auto ref = snapshotCur();
        RCLCPP_INFO(this->get_logger(),
                    "参考点(本轮起点) = 实测 [x=%.3f y=%.3f z=%.3f]",
                    ref.pose.position.x, ref.pose.position.y, ref.pose.position.z);

        state_ = State::WAIT_TARGET;
        {
            std::lock_guard<std::mutex> lock(tgt_mtx_);
            tgt_ready_ = false;
        }
        requestDetection("请求识别");

        const auto tw = this->now();
        geometry_msgs::msg::PoseStamped target;
        bool got = false;
        while (rclcpp::ok() && !got) {
            {
                std::unique_lock<std::mutex> lock(tgt_mtx_);
                tgt_cv_.wait_for(lock,
                                 std::chrono::duration<double>(request_retry_sec_));
                if (tgt_ready_) {
                    target = pending_target_;
                    tgt_ready_ = false;
                    got = true;
                }
            }
            if (got) {
                break;
            }
            if ((this->now() - tw).seconds() > target_timeout_sec_) {
                break;
            }
            requestDetection("重试请求识别");
        }

        if (!got) {
            RCLCPP_ERROR(this->get_logger(),
                         "%.1fs 内没等到 /arm_end_pose_quaternion，本轮中止（臂停在 Home）。"
                         "排查：④ 是否在出 /photo_data、⑤ 是否收到 camera_info、"
                         "目标是否在 Home 视角内",
                         target_timeout_sec_);
            state_ = State::IDLE;
            return;
        }

        state_ = State::GRASPING;
        if (!doPick(target, ref)) {
            state_ = State::IDLE;
            return;
        }

        RCLCPP_INFO(this->get_logger(), "本轮完成");
    } catch (const std::exception &e) {

        RCLCPP_ERROR(this->get_logger(), "本轮异常，已回到 IDLE：%s", e.what());
    } catch (...) {
        RCLCPP_ERROR(this->get_logger(), "本轮未知异常，已回到 IDLE");
    }

    state_ = State::IDLE;
}

bool PickAndPlaceNode::doPick(const geometry_msgs::msg::PoseStamped &target,
                              const geometry_msgs::msg::PoseStamped &ref)
{
    RCLCPP_INFO(this->get_logger(),
                "the target pose:{x:%.3f, y:%.3f, z:%.3f}",
                target.pose.position.x, target.pose.position.y, target.pose.position.z);

    geometry_msgs::msg::PoseStamped approach = target;
    approach.pose.position.z = target.pose.position.z + 0.15;
    if (approach.pose.position.y > 0.0) {

        RCLCPP_WARN(this->get_logger(),
                    "approach.y=%.3f 超出工作空间，钳回参考点 y=%.3f",
                    approach.pose.position.y, ref.pose.position.y);
        approach.pose.position.y = ref.pose.position.y;
    }
    RCLCPP_WARN(this->get_logger(), "the approach pose:{x:%.3f, y:%.3f, z:%.3f}",
                approach.pose.position.x, approach.pose.position.y, approach.pose.position.z);
    approach.header.stamp = this->now();
    publishPose(approach, "Approach");

    if (!waitForPosition(approach, 0.03, 50.0)) {
        RCLCPP_ERROR(this->get_logger(), "Approach 失败，本轮中止");
        return false;
    }

    geometry_msgs::msg::PoseStamped descent = target;
    descent.pose.position.x = approach.pose.position.x;
    descent.pose.position.y = approach.pose.position.y;
    if (descent.pose.position.z > 0.0 && descent.pose.position.z - 0.10 < 0.0) {
        RCLCPP_WARN(this->get_logger(), "the descent pose = 0.0");
        descent.pose.position.z = target.pose.position.z - 0.08;
    } else {
        descent.pose.position.z = snapshotCur().pose.position.z - 0.08;
    }
    if (descent.pose.position.y > 0.0) {
        descent.pose.position.y = ref.pose.position.y;
    }
    RCLCPP_WARN(this->get_logger(), "the descent pose:{x:%.3f, y:%.3f, z:%.3f}",
                descent.pose.position.x, descent.pose.position.y, descent.pose.position.z);
    descent.header.stamp = this->now();
    publishPose(descent, "Descent");

    if (!waitForPosition(descent, 0.03, 50.0)) {
        RCLCPP_ERROR(this->get_logger(), "Descent 失败，本轮中止");
        return false;
    }

    setGripper(kClose);
    rclcpp::sleep_for(std::chrono::seconds(1));

    state_ = State::RETURNING;
    geometry_msgs::msg::PoseStamped back_pose;
    back_pose.header.frame_id = "base_link";
    back_pose.header.stamp = this->now();
    back_pose.pose.position.x = 0.0;
    back_pose.pose.position.y = 0.0;
    back_pose.pose.position.z = 0.1;
    back_pose.pose.orientation.x = 0.0;
    back_pose.pose.orientation.y = 0.0;
    back_pose.pose.orientation.z = 0.0;
    publishPose(back_pose, "抓取后 → 回位");

    if (!waitForPosition(back_pose, 0.02, 50.0)) {
        RCLCPP_WARN(this->get_logger(), "回位超时，但抓取已完成");
    }

    std_msgs::msg::Bool res;
    res.data = true;
    result_pub_->publish(res);

    RCLCPP_INFO(this->get_logger(), "抓取流程完成");
    return true;
}

int main(int argc, char **argv)
{
    setlocale(LC_ALL, "");
    rclcpp::init(argc, argv);

    auto node = std::make_shared<PickAndPlaceNode>();

    rclcpp::executors::MultiThreadedExecutor executor;
    executor.add_node(node);
    executor.spin();

    rclcpp::shutdown();
    return 0;
}
