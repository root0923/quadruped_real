#include <chrono>
#include <deque>
#include <tuple>
#include <vector>
#include <cmath>
#include <memory>
#include <algorithm>
#include <mutex>

#include "rclcpp/rclcpp.hpp"
#include "nav_msgs/msg/occupancy_grid.hpp"
#include "sensor_msgs/msg/laser_scan.hpp"
#include "sensor_msgs/msg/region_of_interest.hpp"
#include "geometry_msgs/msg/pose_with_covariance_stamped.hpp"
#include "geometry_msgs/msg/transform_stamped.hpp"
#include "std_srvs/srv/empty.hpp"

#include "tf2/LinearMath/Quaternion.h"
#include "tf2/LinearMath/Matrix3x3.h"
#include "tf2/LinearMath/Transform.h"
#include "tf2_geometry_msgs/tf2_geometry_msgs.h"
#include "tf2_ros/buffer.h"
#include "tf2_ros/transform_broadcaster.h"
#include "tf2_ros/transform_listener.h"

#include <opencv2/opencv.hpp>

using namespace std::chrono_literals;

class LidarLocalization : public rclcpp::Node
{
public:
  LidarLocalization()
  : Node("lidar_localization_node"),

    lidar_x_(0.0), lidar_y_(0.0), lidar_yaw_(0.0),
    map_received_(false),
    first_scan_(true)
  {

    this->declare_parameter<std::string>("base_frame", "base");
    this->declare_parameter<std::string>("odom_frame", "odom");
    this->declare_parameter<std::string>("laser_frame", "livox_frame");
    this->declare_parameter<std::string>("amcl_topic", "amcl_pose");
    this->declare_parameter<bool>("enable_debug", false);

    this->get_parameter("base_frame", base_frame_);
    this->get_parameter("odom_frame", odom_frame_);
    this->get_parameter("laser_frame", laser_frame_);
    this->get_parameter("amcl_topic", amcl_topic_);

    tf_buffer_ = std::make_shared<tf2_ros::Buffer>(this->get_clock());
    tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);
    tf_broadcaster_ = std::make_shared<tf2_ros::TransformBroadcaster>(this);

    auto map_qos = rclcpp::QoS(rclcpp::KeepLast(1)).transient_local().reliable();
    map_sub_ = this->create_subscription<nav_msgs::msg::OccupancyGrid>(
      "map", map_qos, std::bind(&LidarLocalization::mapCallback, this, std::placeholders::_1));

    scan_sub_ = this->create_subscription<sensor_msgs::msg::LaserScan>(
      "scan", rclcpp::SensorDataQoS(), std::bind(&LidarLocalization::scanCallback, this, std::placeholders::_1));

    amcl_sub_ = this->create_subscription<geometry_msgs::msg::PoseWithCovarianceStamped>(
      amcl_topic_, 1, std::bind(&LidarLocalization::amclCallback, this, std::placeholders::_1));

    timer_ = this->create_wall_timer(33ms, std::bind(&LidarLocalization::publishTF, this));

    RCLCPP_INFO(this->get_logger(), "定位节点已启动。请确保 amcl 的 tf_broadcast = false");
  }

private:

  nav_msgs::msg::OccupancyGrid map_msg_;
  cv::Mat map_process_;

  tf2::Transform map_to_odom_;
  std::mutex tf_mutex_;

  tf2::Transform last_odom_pose_;
  bool odom_initialized_ = false;

  double lidar_x_, lidar_y_, lidar_yaw_;

  double map_res_;
  double map_origin_x_, map_origin_y_;
  int map_width_, map_height_;

  rclcpp::Subscription<nav_msgs::msg::OccupancyGrid>::SharedPtr map_sub_;
  rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr scan_sub_;
  rclcpp::Subscription<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr amcl_sub_;
  rclcpp::TimerBase::SharedPtr timer_;
  std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;
  std::shared_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;

  std::string base_frame_, odom_frame_, laser_frame_, amcl_topic_;

  bool map_received_, first_scan_;

  void mapCallback(const nav_msgs::msg::OccupancyGrid::SharedPtr msg)
  {
    map_msg_ = *msg;
    map_res_ = msg->info.resolution;
    map_origin_x_ = msg->info.origin.position.x;
    map_origin_y_ = msg->info.origin.position.y;
    map_width_ = msg->info.width;
    map_height_ = msg->info.height;

    cv::Mat grid(map_height_, map_width_, CV_8UC1);
    for (int i = 0; i < map_height_ * map_width_; i++) {
        int8_t val = msg->data[i];
        if (val == 100) grid.data[i] = 255;
        else grid.data[i] = 0;
    }

    cv::GaussianBlur(grid, map_process_, cv::Size(7, 7), 2.0);

    map_received_ = true;
    RCLCPP_INFO(this->get_logger(), "地图已加载并预处理");
  }

  void amclCallback(const geometry_msgs::msg::PoseWithCovarianceStamped::SharedPtr msg)
  {
    if (!map_received_) return;

    tf2::Transform map_to_base_amcl;
    tf2::fromMsg(msg->pose.pose, map_to_base_amcl);

    tf2::Transform odom_to_base;
    try {
        if(!getOdomPose(odom_to_base)) return;
    } catch(...) { return; }

    std::lock_guard<std::mutex> lock(tf_mutex_);
    map_to_odom_ = map_to_base_amcl * odom_to_base.inverse();

    double r, p, y;

    tf2::Matrix3x3(map_to_base_amcl.getRotation()).getRPY(r, p, y);

    lidar_x_ = map_to_base_amcl.getOrigin().x();
    lidar_y_ = map_to_base_amcl.getOrigin().y();
    lidar_yaw_ = y;

    odom_initialized_ = false;
    RCLCPP_INFO(this->get_logger(), "已通过 AMCL 重置位姿");
  }

  void scanCallback(const sensor_msgs::msg::LaserScan::SharedPtr msg)
  {
    if (!map_received_ || map_process_.empty()) return;

    tf2::Transform current_odom_pose;
    if (!getOdomPose(current_odom_pose)) return;

    if (!odom_initialized_) {
        last_odom_pose_ = current_odom_pose;
        odom_initialized_ = true;
        return;
    }

    std::unique_lock<std::mutex> lock(tf_mutex_);
    tf2::Transform predicted_map_pose = map_to_odom_ * current_odom_pose;
    lock.unlock();

    double pred_x = predicted_map_pose.getOrigin().x();
    double pred_y = predicted_map_pose.getOrigin().y();
    double r, p, pred_yaw;

    tf2::Matrix3x3(predicted_map_pose.getRotation()).getRPY(r, p, pred_yaw);

    std::vector<cv::Point2f> points_base_link;
    for (size_t i = 0; i < msg->ranges.size(); i+=2) {
        double rng = msg->ranges[i];
        if (rng < msg->range_min || rng > msg->range_max) continue;
        double ang = msg->angle_min + i * msg->angle_increment;

        float lx = rng * cos(ang);
        float ly = rng * sin(ang);
        points_base_link.push_back(cv::Point2f(lx, ly));
    }

    double best_x = pred_x;
    double best_y = pred_y;
    double best_yaw = pred_yaw;
    double max_score = -1.0;

    int search_step_xy = 3;
    int search_step_yaw = 5;
    double yaw_step = 0.5 * (M_PI / 180.0);
    double resolution = map_res_;

    for (int dyaw_i = -search_step_yaw; dyaw_i <= search_step_yaw; ++dyaw_i) {
        double curr_yaw = pred_yaw + dyaw_i * yaw_step;
        double cos_v = cos(curr_yaw);
        double sin_v = sin(curr_yaw);

        for (int dy = -search_step_xy; dy <= search_step_xy; ++dy) {
            for (int dx = -search_step_xy; dx <= search_step_xy; ++dx) {

                double curr_x = pred_x + dx * resolution;
                double curr_y = pred_y + dy * resolution;

                double score = 0;
                int valid_pts = 0;

                for (const auto& pt : points_base_link) {
                    double map_pt_x = curr_x + (pt.x * cos_v - pt.y * sin_v);
                    double map_pt_y = curr_y + (pt.x * sin_v + pt.y * cos_v);

                    int u = (map_pt_x - map_origin_x_) / resolution;
                    int v = (map_pt_y - map_origin_y_) / resolution;

                    if (u >= 0 && u < map_width_ && v >= 0 && v < map_height_) {
                        score += map_process_.at<uchar>(v, u);
                        valid_pts++;
                    }
                }

                if (valid_pts > 0 && score > max_score) {
                    max_score = score;
                    best_x = curr_x;
                    best_y = curr_y;
                    best_yaw = curr_yaw;
                }
            }
        }
    }

    if (max_score > 0) {
        tf2::Transform best_map_pose;
        best_map_pose.setOrigin(tf2::Vector3(best_x, best_y, 0));
        tf2::Quaternion q;
        q.setRPY(0, 0, best_yaw);
        best_map_pose.setRotation(q);

        lock.lock();

        double alpha = 0.3;
        tf2::Transform target_tf = best_map_pose * current_odom_pose.inverse();

        tf2::Vector3 trans = map_to_odom_.getOrigin().lerp(target_tf.getOrigin(), alpha);
        tf2::Quaternion rot = map_to_odom_.getRotation().slerp(target_tf.getRotation(), alpha);

        map_to_odom_.setOrigin(trans);
        map_to_odom_.setRotation(rot);

        lidar_x_ = best_x;
        lidar_y_ = best_y;
        lidar_yaw_ = best_yaw;
        lock.unlock();
    }

    last_odom_pose_ = current_odom_pose;
  }

  bool getOdomPose(tf2::Transform& transform) {
      try {
          if (tf_buffer_->canTransform(odom_frame_, base_frame_, rclcpp::Time(0))) {
              auto msg = tf_buffer_->lookupTransform(odom_frame_, base_frame_, rclcpp::Time(0));
              tf2::fromMsg(msg.transform, transform);
              return true;
          }
      } catch (tf2::TransformException &ex) {
          RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 1000, "等待 Odom TF...");
      }
      return false;
  }

  void publishTF()
  {
      if (!map_received_) return;

      std::lock_guard<std::mutex> lock(tf_mutex_);

      geometry_msgs::msg::TransformStamped tf_msg;
      tf_msg.header.stamp = this->get_clock()->now();
      tf_msg.header.frame_id = "map";
      tf_msg.child_frame_id = odom_frame_;
      tf_msg.transform = tf2::toMsg(map_to_odom_);

      tf_broadcaster_->sendTransform(tf_msg);
  }
};

int main(int argc, char **argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<LidarLocalization>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
