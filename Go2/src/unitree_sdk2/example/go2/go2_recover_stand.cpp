/**********************************************************************
 让卧倒的 Go2 重新站起来（过热/摔倒后恢复）

 用法:
   ./go2_recover_stand eth0          # 交互式: 先看温度，回车后执行
   ./go2_recover_stand eth0 --force  # 不确认，直接恢复站立
   ./go2_recover_stand eth0 --temp   # 只打印温度/姿态，不做任何动作

 动作: RecoveryStand()  —— 从任意姿态（含侧翻、趴地）恢复到站立
***********************************************************************/

#include <iostream>
#include <string>
#include <unistd.h>

#include <unitree/robot/go2/sport/sport_client.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>
#include <unitree/idl/go2/LowState_.hpp>

#define TOPIC_LOWSTATE "rt/lowstate"

// NTC 温度阈值(℃): 超过就认为还在过热保护区间，不建议立刻起身
static const int TEMP_WARN = 65;
static const int TEMP_DANGER = 75;

using namespace unitree::common;
using namespace unitree::robot;

unitree_go::msg::dds_::LowState_ g_state;
bool g_recv = false;

void LowStateHandler(const void *message)
{
    g_state = *(unitree_go::msg::dds_::LowState_ *)message;
    g_recv = true;
}

int main(int argc, char **argv)
{
    std::string iface = "eth0";
    bool force = false, tempOnly = false;

    for (int i = 1; i < argc; i++)
    {
        std::string a = argv[i];
        if (a == "--force")      force = true;
        else if (a == "--temp")  tempOnly = true;
        else                     iface = a;
    }
    std::cout << "networkInterface: " << iface << std::endl;

    ChannelFactory::Instance()->Init(0, iface);

    /* 订阅 lowstate 读温度/姿态 */
    ChannelSubscriberPtr<unitree_go::msg::dds_::LowState_> suber;
    suber.reset(new ChannelSubscriber<unitree_go::msg::dds_::LowState_>(TOPIC_LOWSTATE));
    suber->InitChannel(std::bind(&LowStateHandler, std::placeholders::_1), 1);

    std::cout << "等待机器人状态..." << std::endl;
    for (int i = 0; i < 40 && !g_recv; i++) usleep(100000);
    if (!g_recv)
    {
        std::cout << "!! 收不到 rt/lowstate，检查网口/网线 (机器人主控 192.168.123.161)" << std::endl;
        return 1;
    }

    int  t1   = g_state.temperature_ntc1();
    int  t2   = g_state.temperature_ntc2();
    float roll  = g_state.imu_state().rpy()[0];
    float pitch = g_state.imu_state().rpy()[1];
    float yaw   = g_state.imu_state().rpy()[2];
    float volt  = g_state.power_v();

    std::cout << "-------------------- 当前状态 --------------------" << std::endl;
    std::cout << "温度 NTC1: " << t1 << " ℃   NTC2: " << t2 << " ℃" << std::endl;
    std::cout << "姿态 rpy : " << roll << ", " << pitch << ", " << yaw
              << " rad  (pitch/roll 绝对值大说明是趴着/侧翻)" << std::endl;
    std::cout << "电池电压 : " << volt << " V" << std::endl;
    std::cout << "12 关节角度 q (rad), 每条腿 髋/大腿/小腿:" << std::endl;
    for (int leg = 0; leg < 4; leg++)
    {
        std::cout << "  腿" << leg << " ("
                  << (leg == 0 ? "FR" : leg == 1 ? "FL" : leg == 2 ? "RR" : "RL") << "): ";
        for (int j = 0; j < 3; j++)
            std::cout << g_state.motor_state()[leg * 3 + j].q() << "  ";
        std::cout << std::endl;
    }
    std::cout << "  参考: 大腿≈0.9 小腿≈-1.8 为站立; 大腿≈1.36 小腿≈-2.65 为折叠卧倒" << std::endl;
    std::cout << "--------------------------------------------------" << std::endl;

    if (t1 >= TEMP_DANGER || t2 >= TEMP_DANGER)
    {
        std::cout << "!! 温度过高(" << TEMP_DANGER << "℃ 以上)，很可能仍在过热保护中。" << std::endl
                  << "   此时强行起身可能失败或触发再次保护，建议先断电静置降温 10~20 分钟。" << std::endl;
    }
    else if (t1 >= TEMP_WARN || t2 >= TEMP_WARN)
    {
        std::cout << "!  温度偏高，建议再散热一会儿再做恢复站立。" << std::endl;
    }

    if (tempOnly) return 0;

    if (!force)
    {
        std::cout << "确认要执行 RecoveryStand（恢复站立）吗？回车继续，Ctrl-C 取消..." << std::endl;
        std::cin.ignore();
    }

    /* sport_mode 服务调用 */
    unitree::robot::go2::SportClient sport;
    sport.SetTimeout(10.0f);
    sport.Init();

    std::cout << "调用 RecoveryStand() ..." << std::endl;
    int32_t ret = sport.RecoveryStand();
    std::cout << "RecoveryStand ret = " << ret << "  (0 = 成功)" << std::endl;

    if (ret != 0)
    {
        std::cout << "恢复失败，尝试 StandUp() ..." << std::endl;
        int32_t ret2 = sport.StandUp();
        std::cout << "StandUp ret = " << ret2 << std::endl;
    }

    sleep(3);
    std::cout << "结束。若仍趴着: 1) 确认运动服务运动模式已开启(用 go2_robot_state_client 切 sport_mode)"
              << " 2) 等温度降到 60℃ 以下再试。" << std::endl;
    return 0;
}
