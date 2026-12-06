/**********************************************************************
 Go2 诊断: 看 lowstate 是否在刷新、电机温度、运动服务状态/错误码
 用法: ./go2_diag eth0
***********************************************************************/
#include <iostream>
#include <iomanip>
#include <unistd.h>

#include <unitree/robot/channel/channel_subscriber.hpp>
#include <unitree/idl/go2/LowState_.hpp>
#include <unitree/idl/go2/SportModeState_.hpp>
#include <unitree/robot/go2/robot_state/robot_state_client.hpp>

#define TOPIC_LOWSTATE       "rt/lowstate"
#define TOPIC_SPORTMODESTATE "rt/sportmodestate"

using namespace unitree::common;
using namespace unitree::robot;

unitree_go::msg::dds_::LowState_ g_low;
unitree_go::msg::dds_::SportModeState_ g_sport;
volatile int g_lowCnt = 0, g_sportCnt = 0;

void LowHandler(const void *m)
{
    g_low = *(unitree_go::msg::dds_::LowState_ *)m;
    g_lowCnt++;
}
void SportHandler(const void *m)
{
    g_sport = *(unitree_go::msg::dds_::SportModeState_ *)m;
    g_sportCnt++;
}

int main(int argc, char **argv)
{
    std::string iface = (argc > 1) ? argv[1] : "eth0";
    ChannelFactory::Instance()->Init(0, iface);

    auto low = std::make_shared<ChannelSubscriber<unitree_go::msg::dds_::LowState_>>(TOPIC_LOWSTATE);
    low->InitChannel(std::bind(&LowHandler, std::placeholders::_1), 1);
    auto sport = std::make_shared<ChannelSubscriber<unitree_go::msg::dds_::SportModeState_>>(TOPIC_SPORTMODESTATE);
    sport->InitChannel(std::bind(&SportHandler, std::placeholders::_1), 1);

    std::cout << "采样中(3 秒)..." << std::endl;
    sleep(3);

    std::cout << "\n=== 数据流 ===" << std::endl;
    std::cout << "rt/lowstate       收到 " << g_lowCnt << " 帧 / 3s" << std::endl;
    std::cout << "rt/sportmodestate 收到 " << g_sportCnt << " 帧 / 3s" << std::endl;
    if (g_lowCnt == 0)
        std::cout << "  !! lowstate 完全没有数据 —— 底层控制板没在广播" << std::endl;

    uint32_t t1 = g_low.tick();
    sleep(1);
    uint32_t t2 = g_low.tick();
    std::cout << "lowstate tick: " << t1 << " -> " << t2
              << (t1 == t2 ? "   !! tick 不变, 数据是死的/冻结的" : "   (在刷新)") << std::endl;

    std::cout << "\n=== 电机 (12 腿关节) ===" << std::endl;
    std::cout << "序号  模式  q        温度  tau_est  lost" << std::endl;
    for (int i = 0; i < 12; i++)
    {
        const auto &ms = g_low.motor_state()[i];
        std::cout << std::setw(3) << i << "  "
                  << std::setw(4) << (int)ms.mode() << "  "
                  << std::setw(8) << std::fixed << std::setprecision(4) << ms.q() << "  "
                  << std::setw(4) << (int)ms.temperature() << "  "
                  << std::setw(7) << std::setprecision(2) << ms.tau_est() << "  "
                  << ms.lost() << std::endl;
    }

    std::cout << "\n=== 运动服务状态 (rt/sportmodestate) ===" << std::endl;
    std::cout << "mode        : " << (int)g_sport.mode() << std::endl;
    std::cout << "gait_type   : " << (int)g_sport.gait_type() << std::endl;
    std::cout << "error_code  : " << g_sport.error_code() << std::endl;
    std::cout << "body_height : " << g_sport.body_height() << std::endl;
    std::cout << "position    : " << g_sport.position()[0] << ", "
              << g_sport.position()[1] << ", " << g_sport.position()[2] << std::endl;
    std::cout << "imu rpy     : " << g_sport.imu_state().rpy()[0] << ", "
              << g_sport.imu_state().rpy()[1] << ", " << g_sport.imu_state().rpy()[2] << std::endl;
    std::cout << "板温 ntc1/2 : " << (int)g_low.temperature_ntc1() << " / "
              << (int)g_low.temperature_ntc2() << " ℃" << std::endl;

    /* 只读: 列出机器人各服务状态, 不做任何切换 */
    std::cout << "\n=== 服务列表 (只读查询) ===" << std::endl;
    unitree::robot::go2::RobotStateClient rsc;
    rsc.SetTimeout(10.0f);
    rsc.Init();
    std::vector<unitree::robot::go2::ServiceState> list;
    int32_t ret = rsc.ServiceList(list);
    std::cout << "ServiceList ret = " << ret << ", 共 " << list.size() << " 个" << std::endl;
    for (size_t i = 0; i < list.size(); i++)
    {
        std::cout << "  " << std::setw(22) << std::left << list[i].name
                  << " status=" << list[i].status
                  << " protect=" << list[i].protect << std::endl;
    }
    return 0;
}
