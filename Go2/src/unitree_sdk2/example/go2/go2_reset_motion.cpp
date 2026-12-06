/**********************************************************************
 尝试软件解锁: 释放运动服务 -> 重新选择 sport_mode -> 再恢复站立
 用于运动服务卡在 mode=0 / err=100 空闲态、接受指令但不执行的情况

 用法: ./go2_reset_motion eth0 [--stand]
       不带 --stand 只做 释放+重选 并打印结果，不发站立指令
***********************************************************************/
#include <iostream>
#include <unistd.h>

#include <unitree/robot/go2/sport/sport_client.hpp>
#include <unitree/robot/b2/motion_switcher/motion_switcher_client.hpp>

using namespace unitree::common;
using namespace unitree::robot;
using namespace unitree::robot::b2;

void ShowMode(MotionSwitcherClient &msc, const char *tag)
{
    std::string form, name;
    int32_t ret = msc.CheckMode(form, name);
    std::cout << tag << ": CheckMode ret=" << ret
              << " form='" << form << "' name='" << name << "'"
              << (name.empty() ? "  (当前没有运动服务被选中)" : "") << std::endl;
}

int main(int argc, char **argv)
{
    std::string iface = (argc > 1) ? argv[1] : "eth0";
    bool doStand = false;
    for (int i = 1; i < argc; i++)
        if (std::string(argv[i]) == "--stand") doStand = true;

    ChannelFactory::Instance()->Init(0, iface);

    MotionSwitcherClient msc;
    msc.SetTimeout(10.0f);
    msc.Init();

    ShowMode(msc, "初始         ");

    std::cout << "\n>>> ReleaseMode() 释放当前运动服务 ..." << std::endl;
    int32_t ret = msc.ReleaseMode();
    std::cout << "    ret = " << ret << std::endl;
    sleep(3);
    ShowMode(msc, "释放后       ");

    std::cout << "\n>>> SelectMode(\"normal\") 重新选择 sport_mode ..." << std::endl;
    ret = msc.SelectMode("normal");
    std::cout << "    ret = " << ret << "  (0=成功, 7404/7405 等为失败码)" << std::endl;
    sleep(5);
    ShowMode(msc, "重选后       ");

    if (!doStand)
    {
        std::cout << "\n(未指定 --stand, 不发站立指令)" << std::endl;
        return 0;
    }

    unitree::robot::go2::SportClient sc;
    sc.SetTimeout(10.0f);
    sc.Init();
    std::cout << "\n>>> RecoveryStand() ..." << std::endl;
    ret = sc.RecoveryStand();
    std::cout << "    ret = " << ret << std::endl;
    sleep(4);

    std::cout << ">>> BalanceStand() 兜底 ..." << std::endl;
    ret = sc.BalanceStand();
    std::cout << "    ret = " << ret << std::endl;
    sleep(4);
    return 0;
}
