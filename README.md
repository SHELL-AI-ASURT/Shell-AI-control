# Shell-AI-control
This repo will have the code files for our control system
Command to launch Gazebo: cd to simulator
colcon build --symlink-install &&   source install/setup.bash &&   ros2 launch shell_car_model gz_simulator_launch.py
Command to launch Control: cd to Shell-AI Control
colcon build --packages-select control_test && source ./install/setup.bash && ros2 launch control_test control_launch.py use_gazebo:=true


For running Docker Container : cd to Shell-AI Control
sudo docker compose build control
sudo docker compose up control
