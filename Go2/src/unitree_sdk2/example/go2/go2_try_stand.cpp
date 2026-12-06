/**********************************************************************
 实时观察 RecoveryStand 调用前后运动服务的 mode/progress/error_code
 -- 判断运动服务到底有没有真的在执行动作
 用法: ./go2_try_stand eth0 [api_id]   默认 1006 RecoveryStand
***********************************************************************/
#include <iostream>
#include <iomanip>
#include <unistd.h>

#include <unitree/robot/go2/sport/sport_client.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>
#include <unitree/idl/go2/LowState_.hpp>
#include <unitree/idl/go2/SportModeState_.hpp>

#define TOPIC_LOWSTATE       "rt/lowstate"
#define TOPIC_SPORTMODESTATE "rt/sportmodestate"

using namespace unitree::common;
using namespace unitree::robot;

unitree_go::msg::dds_::LowState_ g_low;
unitree_go::msg::dds_::SportModeState_ g_sport;

void LowHandler(const void *m) { g_low = *(unitree_go::msg::dds_::LowState_ *)m; }
void SportHandler(const void *m) { g_sport = *(unitree_go::msg::dds_::SportModeState_ *)m; }

void Print(const char *tag, double t)
{
    float calf = g_low.motor_state()[2].q();   // FR 小腿
    float thigh = g_low.motor_state()[1].q();  // FR 大腿
    std::cout << std::setw(18) << tag << " t=" << std::fixed << std::setprecision(1) << t << "s"
              << "  mode=" << (int)g_sport.mode()
              << "  err=" << g_sport.error_code()
              << "  prog=" << std::setprecision(2) << g_sport.progress()
              << "  gait=" << (int)g_sport.gait_type()
              << "  h=" << g_sport.body_height()
              << "  大腿=" << std::setprecision(3) << thigh
              << " 小腿=" << calf << std::endl;
}

int main(int argc, char **argv)
{
    std::string iface = (argc > 1) ? argv[1] : "eth0";
    int apiId = (argc > 2) ? atoi(argv[2]) : 1006;   // 1006=RecoveryStand 1004=StandUp 1002=BalanceStand

    ChannelFactory::Instance()->Init(0, iface);
    auto low = std::make_shared<ChannelSubscriber<unitree_go::msg::dds_::LowState_>>(TOPIC_LOWSTATE);
    low->InitChannel(std::bind(&LowHandler, std::placeholders::_1), 1);
    auto sport = std::make_shared<ChannelSubscriber<unitree_go::msg::dds_::SportModeState_>>(TOPIC_SPORTMODESTATE);
    sport->InitChannel(std::bind(&SportHandler, std::placeholders::_1), 1);
    sleep(2);

    Print("调用前", 0);

    unitree::robot::go2::SportClient sc;
    sc.SetTimeout(10.0f);
    sc.Init();

    const char *name = (apiId == 1006) ? "RecoveryStand" : (apiId == 1004) ? "StandUp"
                     : (apiId == 1002) ? "BalanceStand"  : (apiId == 1001) ? "Damp" : "Unknown";
    std::cout << "\n>>> 调用 " << name << " (api_id=" << apiId << ") ..." << std::endl;
    int32_t ret = (apiId == 1006) ? sc.RecoveryStand()
                : (apiId == 1004) ? sc.StandUp()
                : (apiId == 1002) ? sc.BalanceStand()
                : (apiId == 1001) ? sc.Damp() : -999;
    std::cout << ">>> 返回 ret = " << ret << "\n" << std::endl;

    for (int i = 1; i <= 10; i++)
    {
        usleep(500000);
        Print("调用后", i * 0.5);
    }
    return 0;
}
