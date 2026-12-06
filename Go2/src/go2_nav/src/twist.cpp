
#include "rclcpp/rclcpp.hpp"
#include "unitree_api/msg/request.hpp"
#include "geometry_msgs/msg/twist.hpp"
#include "sport_model.hpp"
#include "nlohmann/json.hpp"

using namespace std::placeholders;

class Twsit2Request: public rclcpp::Node{
public:
    Twsit2Request():Node("twsit2request_node"){
        RCLCPP_INFO(this->get_logger(),"convert geometry_msgs::msg::Twist to unitree_api::msg::Request.");

        req_pub_ = this->create_publisher<unitree_api::msg::Request>("/api/sport/request",10);

        twist_sub_ = this->create_subscription<geometry_msgs::msg::Twist>
                    ("cmd_vel",10,std::bind(&Twsit2Request::twist_to_request,this,_1));

    }
private:
    rclcpp::Publisher<unitree_api::msg::Request>::SharedPtr req_pub_;
    rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr twist_sub_;
    void twist_to_request(const geometry_msgs::msg::Twist::SharedPtr twist){
        unitree_api::msg::Request request;
        auto api_id = ROBOT_SPORT_API_ID_BALANCESTAND;

        double x = twist->linear.x;
        double y = twist->linear.y;
        double th = twist->angular.z;
        if (x != 0 || y !=0 || th != 0)
        {
            api_id = ROBOT_SPORT_API_ID_MOVE;

            nlohmann::json js;
            js["x"] = x;
            js["y"] = y;
            js["z"] = th;
            request.parameter = js.dump();
            RCLCPP_INFO(this->get_logger(),"current speed: %s",request.parameter.c_str());
        }

        request.header.identity.api_id = api_id;
        req_pub_->publish(request);
    }
};

int main(int argc, char const *argv[])
{

    rclcpp::init(argc,argv);

    rclcpp::spin(std::make_shared<Twsit2Request>());

    rclcpp::shutdown();
    return 0;
}
