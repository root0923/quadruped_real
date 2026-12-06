#include <memory>
#include <string>
#include <vector>
#include <tuple>
#include <cctype>
#include <stdexcept>
#include <functional>
#include <future>
#include <thread>
#include <mutex>
#include <cstring>

#include <sys/socket.h>
#include <netinet/in.h>
#include <unistd.h>
#include <arpa/inet.h>

#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <nav2_msgs/action/navigate_to_pose.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <tf2/LinearMath/Quaternion.h>

class TcpNavListener : public rclcpp::Node
{
public:
  using NavigateToPose           = nav2_msgs::action::NavigateToPose;
  using GoalHandleNavigateToPose = rclcpp_action::ClientGoalHandle<NavigateToPose>;
  using GoalHandlePtr            = GoalHandleNavigateToPose::SharedPtr;
  using GoalHandleFuture         = std::shared_future<GoalHandlePtr>;

  TcpNavListener()
  : Node("tcp_nav_listener"),
    current_goal_idx_(0),
    tcp_port_(8080),
    tcp_running_(true),
    is_navigating_(false)
  {
    using namespace std::chrono_literals;

    nav_client_ = rclcpp_action::create_client<NavigateToPose>(
      this,
      "navigate_to_pose"
    );

    RCLCPP_INFO(this->get_logger(), "等待 navigate_to_pose action server...");
    if (!nav_client_->wait_for_action_server(3s)) {
      RCLCPP_WARN(this->get_logger(), "Action server 尚未就绪 (将在收到指令时再次尝试)");
    } else {
      RCLCPP_INFO(this->get_logger(), "Action server 已连接");
    }

    tcp_thread_ = std::thread(&TcpNavListener::tcpListenerLoop, this);

    RCLCPP_INFO(this->get_logger(),
      "节点已启动，正在 TCP 端口 %d 等待指令...", tcp_port_);
  }

  ~TcpNavListener()
  {

    tcp_running_ = false;
    if (server_fd_ > 0) {
      shutdown(server_fd_, SHUT_RDWR);
      close(server_fd_);
    }
    if (tcp_thread_.joinable()) {
      tcp_thread_.join();
    }
  }

private:

  void tcpListenerLoop()
  {
    struct sockaddr_in address;
    int opt = 1;
    int addrlen = sizeof(address);

    if ((server_fd_ = socket(AF_INET, SOCK_STREAM, 0)) == 0) {
      RCLCPP_ERROR(this->get_logger(), "Socket 创建失败");
      return;
    }

    if (setsockopt(server_fd_, SOL_SOCKET, SO_REUSEADDR | SO_REUSEPORT, &opt, sizeof(opt))) {
      RCLCPP_ERROR(this->get_logger(), "Setsockopt 失败");
      return;
    }

    address.sin_family = AF_INET;
    address.sin_addr.s_addr = INADDR_ANY;
    address.sin_port = htons(tcp_port_);

    if (bind(server_fd_, (struct sockaddr *)&address, sizeof(address)) < 0) {
      RCLCPP_ERROR(this->get_logger(), "Bind 失败 (端口可能被占用)");
      return;
    }

    if (listen(server_fd_, 3) < 0) {
      RCLCPP_ERROR(this->get_logger(), "Listen 失败");
      return;
    }

    RCLCPP_INFO(this->get_logger(), "TCP 监听线程已就绪");

    while (tcp_running_ && rclcpp::ok()) {
      int new_socket = accept(server_fd_, (struct sockaddr *)&address, (socklen_t*)&addrlen);
      if (new_socket < 0) {
        if (tcp_running_) RCLCPP_WARN(this->get_logger(), "Accept 失败");
        continue;
      }

      char buffer[1024] = {0};
      ssize_t valread = read(new_socket, buffer, 1024);

      if (valread > 0) {
        std::string json_str(buffer);
        RCLCPP_INFO(this->get_logger(), "[TCP] 收到数据: %s", json_str.c_str());

        processReceivedJson(json_str);
      }

      close(new_socket);
    }
  }

  void processReceivedJson(const std::string &json_str)
  {
    try {

      auto getValue = [&](const std::string &key) -> double {
        size_t key_pos = json_str.find(key);
        if (key_pos == std::string::npos) throw std::runtime_error("Key missing: " + key);

        size_t colon_pos = json_str.find(':', key_pos);
        if (colon_pos == std::string::npos) throw std::runtime_error("Format error after: " + key);

        size_t value_start = colon_pos + 1;

        while (value_start < json_str.size() && std::isspace(static_cast<unsigned char>(json_str[value_start]))) {
          value_start++;
        }

        size_t value_end = json_str.find_first_of(",}", value_start);
        if (value_end == std::string::npos) value_end = json_str.size();

        std::string value_str = json_str.substr(value_start, value_end - value_start);

        if (value_str.empty()) throw std::runtime_error("Empty value for key: " + key);

        try {
          return std::stod(value_str);
        } catch (const std::invalid_argument &e) {
          throw std::runtime_error("Invalid number for key " + key + ": " + value_str);
        } catch (const std::out_of_range &e) {
          throw std::runtime_error("Number out of range for key " + key + ": " + value_str);
        }
      };

      double x   = getValue("\"x\"");
      double y   = getValue("\"y\"");
      double yaw = getValue("\"yaw\"");

      RCLCPP_INFO(this->get_logger(), "解析成功: 目标 (%.2f, %.2f), 偏航 %.2f", x, y, yaw);

      {
        std::lock_guard<std::mutex> lock(nav_mutex_);

        if (is_navigating_) {
            RCLCPP_WARN(this->get_logger(), "检测到新指令，取消旧任务并执行新任务");
            if(current_goal_handle_) {
                nav_client_->async_cancel_goal(current_goal_handle_);
            }
        }

        waypoints_.clear();
        waypoints_.push_back(std::make_tuple(x, y, yaw));
        current_goal_idx_ = 0;
      }

      startWaypointNavigation();

    } catch (const std::exception &e) {
      RCLCPP_ERROR(this->get_logger(), "JSON 解析失败: %s (原始数据: %s)", e.what(), json_str.c_str());

    }
  }

  void startWaypointNavigation()
  {
    using namespace std::chrono_literals;

    if (!nav_client_->wait_for_action_server(1s)) {
      RCLCPP_ERROR(this->get_logger(), "Nav2 Action Server 未连接，无法执行指令");
      return;
    }

    std::lock_guard<std::mutex> lock(nav_mutex_);
    if (waypoints_.empty()) return;

    is_navigating_ = true;
    sendNextGoalLocked();
  }

  void sendNextGoalLocked()
  {
    if (current_goal_idx_ >= waypoints_.size()) {
      RCLCPP_INFO(this->get_logger(), "导航任务完成");
      is_navigating_ = false;
      return;
    }

    auto [x, y, yaw] = waypoints_[current_goal_idx_];

    NavigateToPose::Goal goal_msg;
    goal_msg.pose.header.frame_id = "map";
    goal_msg.pose.header.stamp    = this->now();
    goal_msg.pose.pose.position.x = x;
    goal_msg.pose.pose.position.y = y;
    goal_msg.pose.pose.position.z = 0.0;

    tf2::Quaternion q;
    q.setRPY(0.0, 0.0, yaw);
    goal_msg.pose.pose.orientation.x = q.x();
    goal_msg.pose.pose.orientation.y = q.y();
    goal_msg.pose.pose.orientation.z = q.z();
    goal_msg.pose.pose.orientation.w = q.w();

    RCLCPP_INFO(this->get_logger(), "发送目标点 -> x:%.2f y:%.2f", x, y);

    auto goal_options = rclcpp_action::Client<NavigateToPose>::SendGoalOptions();

    goal_options.goal_response_callback =
      std::bind(&TcpNavListener::goalResponseCallback, this, std::placeholders::_1);

    goal_options.result_callback =
      std::bind(&TcpNavListener::resultCallback, this, std::placeholders::_1);

    nav_client_->async_send_goal(goal_msg, goal_options);
  }

  void goalResponseCallback(GoalHandleFuture future)
  {
    auto goal_handle = future.get();
    if (!goal_handle) {
      RCLCPP_ERROR(this->get_logger(), "Nav2 拒绝了该目标点！");
      std::lock_guard<std::mutex> lock(nav_mutex_);
      is_navigating_ = false;
    } else {
      current_goal_handle_ = goal_handle;
    }
  }

  void resultCallback(const GoalHandleNavigateToPose::WrappedResult & result)
  {
    std::lock_guard<std::mutex> lock(nav_mutex_);

    if (result.code == rclcpp_action::ResultCode::SUCCEEDED) {
      RCLCPP_INFO(this->get_logger(), "到达目标点");

      if (is_navigating_) {
          current_goal_idx_++;
          sendNextGoalLocked();
      }
    } else {
      RCLCPP_WARN(this->get_logger(), "导航异常/被取消/中止");
    }
  }

  rclcpp_action::Client<NavigateToPose>::SharedPtr nav_client_;
  GoalHandlePtr current_goal_handle_;

  int server_fd_;
  int tcp_port_;
  bool tcp_running_;
  std::thread tcp_thread_;

  std::mutex nav_mutex_;
  std::vector<std::tuple<double, double, double>> waypoints_;
  std::size_t current_goal_idx_;
  bool is_navigating_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<TcpNavListener>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
