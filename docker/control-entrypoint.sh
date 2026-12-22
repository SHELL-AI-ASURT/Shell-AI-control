#!/bin/bash
set -e
source /opt/ros/humble/setup.bash
source /control_ws/install/setup.bash
exec "$@"
