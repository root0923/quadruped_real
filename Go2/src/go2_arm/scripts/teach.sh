1. 服务器启动大模型服务
./tools/vlm_server_local.sh start
2. NX
sudo bash ~/jezetek/ARX_X5/ARX_CAN/arx_can/arx_can1.sh
ros2 launch arx_x5_controller open_single_arm.launch.py
ros2 launch realsense2_camera rs_launch.py align_depth.enable:=true
source ~/jezetek/env.sh
ros2 run go2_brain go2_brain.py --ros-args -p vlm_url:=http://192.168.43.185:8000   # bbox 服务

3. 启动示教
source ~/jezetek/env.sh
ros2 run go2_arm drag_teach_node.py --object 烟雾弹 --method geometric
ros2 run go2_arm grasp_debug_node.py --object 烟雾弹
ros2 run go2_arm commissioning_check.py --mode 3