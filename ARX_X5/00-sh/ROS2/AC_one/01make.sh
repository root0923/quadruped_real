#!/bin/bash
source ~/.bashrc
workspace=$(pwd)

gnome-terminal -t "L" -x  bash -c "cd ${workspace}; cd ../../..; cd ROS2/X5_ws; rm -rf build install log .catkin_workspace src/CMakeLists.txt;colcon build; exec bash;"
sleep 0.5
gnome-terminal -t "L" -x  bash -c "cd ${workspace}; cd ../../..; cd arx_joy; rm -rf build install log .catkin_workspace src/CMakeLists.txt;colcon build; exec bash;"
sleep 0.5
