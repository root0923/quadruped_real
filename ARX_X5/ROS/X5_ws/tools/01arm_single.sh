#!/bin/bash
source ~/.bashrc
workspace=$(pwd)
gnome-terminal -t "can1" -x bash -c "cd ${workspace}/../../..;cd ARX_CAN/arx_can; ./arx_can1.sh; exec bash;"
sleep 1s
gnome-terminal -t "R5" -x  bash -c "cd ${workspace}/..; source devel/setup.bash && roslaunch arx_r5_controller open_single_arm.launch; exec bash;"
