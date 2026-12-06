#pragma once

#include "arx_hardware_interface/canbase/CanBaseDef.hpp"

#include <iostream>
#include <net/if.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdio.h>
#include <unistd.h>

#include <linux/can.h>

#include <sys/select.h>
#include <sys/socket.h>

#include <sys/ioctl.h>

#include <functional>
#include <memory>
#include <mutex>
#include <string.h>

#include <atomic>

namespace arx {
namespace hw_interface {

class SocketCan : public CanBase {
public:
  SocketCan();
  ~SocketCan();

  bool Init(const char *interface) override;
  bool ExchangeData(CanFrame *frame) override;
  bool WriteData();
  bool ReadData();
  bool IsOpen();
  bool checkOnline();
  void closeReset();

  void setCallBackFunction(const std::function<void(CanFrame *frame)> func);
  void setGetMsgContentFunction(const std::function<void()> func);

  void LoadMutexMsg();

  void Close();

private:
  class impl;
  std::unique_ptr<impl> pimpl;
};
}
}
