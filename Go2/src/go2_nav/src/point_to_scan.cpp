#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/laser_scan.hpp>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/point_types.h>
#include <pcl/point_cloud.h>
#include <limits>
#include <vector>
#include <deque>
#include <algorithm>
#include <cmath>

using namespace std::chrono_literals;

class PointCloudToLaserScan : public rclcpp::Node
{
public:
    PointCloudToLaserScan() : Node("pointcloud_to_laserscan")
    {

        this->declare_parameter("use_height_filter", true);
        this->declare_parameter("min_height", -0.2);
        this->declare_parameter("max_height", 2.0);
        // 默认只保留前方 ±90°(半圈), /scan 出 180 条读数。
        // 角度元数据按"桶中心"发布(见 cloudCallback 末尾), 使
        // ranges.size() 与 Karto 反推的 (angle_max-angle_min)/inc + 1 恒等,
        // 所以 180/270/360 任意 FOV 都不会触发 LaserRangeScan 异常。
        // 想跑整圈: ros2 launch ... driver.launch.py scan_fov:=360
        this->declare_parameter("angle_min", -M_PI / 2.0);
        this->declare_parameter("angle_max", M_PI / 2.0);
        this->declare_parameter("angle_inc", M_PI / 180.0);
        this->declare_parameter("range_min", 0.1);
        this->declare_parameter("range_max", 30.0);
        this->declare_parameter("accumulate_frames", 5);
        this->declare_parameter("interp_radius", 1);

        use_height_filter_ = this->get_parameter("use_height_filter").as_bool();
        min_height_ = this->get_parameter("min_height").as_double();
        max_height_ = this->get_parameter("max_height").as_double();
        angle_min_ = this->get_parameter("angle_min").as_double();
        angle_max_ = this->get_parameter("angle_max").as_double();
        angle_inc_ = this->get_parameter("angle_inc").as_double();
        range_min_ = this->get_parameter("range_min").as_double();
        range_max_ = this->get_parameter("range_max").as_double();
        acc_frames_ = this->get_parameter("accumulate_frames").as_int();
        interp_radius_ = this->get_parameter("interp_radius").as_int();

        bucket_size_ = static_cast<int>(std::ceil((angle_max_ - angle_min_) / angle_inc_));
        full_circle_ = std::fabs((angle_max_ - angle_min_) - 2.0 * M_PI) < 1e-6;
        current_ranges_.assign(bucket_size_, std::numeric_limits<float>::infinity());
        combined_ranges_.assign(bucket_size_, std::numeric_limits<float>::infinity());

        sub_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
            "/livox/lidar", 10,
            std::bind(&PointCloudToLaserScan::cloudCallback, this, std::placeholders::_1));

        pub_ = this->create_publisher<sensor_msgs::msg::LaserScan>("/scan", 10);
    }

private:
    void cloudCallback(const sensor_msgs::msg::PointCloud2::SharedPtr cloud_msg)
    {
        pcl::PointCloud<pcl::PointXYZ> cloud;
        pcl::fromROSMsg(*cloud_msg, cloud);

        std::fill(current_ranges_.begin(), current_ranges_.end(),
                  std::numeric_limits<float>::infinity());

        for (const auto &pt : cloud.points)
        {
            if (use_height_filter_)
            {
                if (pt.z < min_height_ || pt.z > max_height_)
                    continue;
            }
            float r = std::hypot(pt.x, pt.y);
            if (r < range_min_ || r > range_max_)
                continue;
            float ang = std::atan2(pt.y, pt.x);
            if (ang < angle_min_ || ang > angle_max_)
                continue;

            int idx = static_cast<int>((ang - angle_min_) / angle_inc_);
            if (idx < 0 || idx >= bucket_size_)
                continue;

            current_ranges_[idx] = std::min(current_ranges_[idx], r);
        }

        history_.push_back(current_ranges_);
        if (static_cast<int>(history_.size()) > acc_frames_)
            history_.pop_front();

        for (int i = 0; i < bucket_size_; ++i)
        {
            float m = std::numeric_limits<float>::infinity();
            for (auto &frame : history_)
                m = std::min(m, frame[i]);
            combined_ranges_[i] = m;
        }

        for (int i = 0; i < bucket_size_; ++i)
        {
            if (std::isinf(combined_ranges_[i]))
            {
                float best = std::numeric_limits<float>::infinity();
                // 只有覆盖整圈时首尾才物理相邻,回绕插值才成立;
                // 扇区扫描的端点不能从对面借数据,否则会造出幻影障碍。
                for (int d = 1; d <= interp_radius_; ++d)
                {
                    int l = i - d;
                    int r = i + d;
                    if (full_circle_)
                    {
                        l = (l + bucket_size_) % bucket_size_;
                        r = r % bucket_size_;
                    }
                    if (l >= 0)
                        best = std::min(best, combined_ranges_[l]);
                    if (r < bucket_size_)
                        best = std::min(best, combined_ranges_[r]);
                }
                if (!std::isinf(best))
                    combined_ranges_[i] = best;
            }
        }

        auto scan = std::make_unique<sensor_msgs::msg::LaserScan>();
        scan->header.frame_id = cloud_msg->header.frame_id;
        scan->header.stamp = this->now();
        // 发布"桶中心"角度: 分桶用的是 idx = floor((ang - angle_min_)/inc),
        // 即 bin i 覆盖 [angle_min_ + i*inc, +inc), ranges[i] 代表的是该桶
        // 中心的方位, 而不是左边界。
        // 若直接发 angle_min_/angle_max_, slam_toolbox 会按
        //   (angle_max - angle_min)/angle_increment + 1
        // 反推应有读数, 得到 N+1 条(±90°时 181, 整圈时 361), 与实际 N 条
        // 不符 -> Karto 构造 LocalizedRangeScan 抛异常, 每一帧都被丢弃,
        // 表现为 map->odom 恒为单位阵、/map 永远不发布。
        // 用 bucket_size_ 表达 angle_max, 使条数关系由构造成立, 不靠浮点巧合。
        scan->angle_min = angle_min_ + angle_inc_ / 2.0;
        scan->angle_max = scan->angle_min + (bucket_size_ - 1) * angle_inc_;
        scan->angle_increment = angle_inc_;
        scan->time_increment = 0.0;
        scan->scan_time = 0.1;
        scan->range_min = range_min_;
        scan->range_max = range_max_;
        scan->ranges = combined_ranges_;

        pub_->publish(std::move(scan));
    }

    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr sub_;
    rclcpp::Publisher<sensor_msgs::msg::LaserScan>::SharedPtr pub_;

    bool use_height_filter_;
    double min_height_, max_height_;
    double angle_min_, angle_max_, angle_inc_;
    double range_min_, range_max_;
    int acc_frames_, interp_radius_;
    int bucket_size_;
    bool full_circle_;

    std::vector<float> current_ranges_;
    std::vector<float> combined_ranges_;
    std::deque<std::vector<float>> history_;
};

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<PointCloudToLaserScan>());
    rclcpp::shutdown();
    return 0;
}
