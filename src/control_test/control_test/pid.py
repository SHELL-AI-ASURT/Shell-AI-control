import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from geometry_msgs.msg import Twist
from std_msgs.msg import Float32
from nav_msgs.msg import Odometry, Path # Added Path import
import numpy as np
import threading
import math # Added for distance calculation
import matplotlib.pyplot as plt

# ==========================================
# STABILIZED PARAMETERS
# ==========================================
#KP = 1.9           
#KI = 0.47            
#KD = 0.01
KP = 3.4006       
KI = 0.4398           
KD = 0.0336

control_period = 0.1 
MAX_THROTTLE = 1.0   
MAX_LOG_LEN = 200    
STOP_TOLERANCE = 0.2  # [m] Distance to final point to kill throttle
GAZEBO_MAX_SPEED = 4.16667  # m/s
GAZEBO_WHEELBASE = 1.8  # m
GAZEBO_STEERING_LIMIT = 20.0  # degrees
GAZEBO_KP = 0.35
GAZEBO_KI = 0.12
GAZEBO_KD = 0.01

class PIDController(Node):
    def __init__(self): 
        super().__init__('pid_node') 

        self.current_v = 0.0
        self.target_v = 0.0
        self.x, self.y = 0.0, 0.0 # Tracking position
        self.last_error = 0.0
        self.integral_error = 0.0
        self.last_gazebo_speed = None
        self.velocity_errors = []
        self.final_point = None # Stores the end of the track

        self.stop_signal = False
        self.resume_delay = 12.0 #seconds to wait before accelerating
        self.resume_timer = None
        
        self.time_log = []
        self.target_log = []
        self.actual_log = []
        self.error_log = []
        self.lock = threading.Lock()
        self.last_time = self.get_clock().now().nanoseconds / 1e9

        qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )

        self.create_subscription(Odometry, '/state', self.state_cb, qos)
        self.create_subscription(Float32, '/target_velocity', self.target_cb, qos)
        self.create_subscription(Path, '/path', self.path_cb, qos) # Added path sub
        self.throttle_pub = self.create_publisher(Float32, '/throttle', qos)
        self.cmd_vel_pub = None
        self.steering_rad = None
        if self.declare_parameter('use_gazebo', False).value:
            self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', qos)
            self.create_subscription(Float32, '/steer', self.steer_cb, qos)
        self.create_subscription(Float32, '/stop_signal', self.stop_cb, qos)
        self.create_timer(control_period, self.control_loop)

        if self.declare_parameter('enable_plot', True).value:
            threading.Thread(target=self.live_plot_thread, daemon=True).start()

    def state_cb(self, msg):
        self.x = msg.pose.pose.position.x # Update position
        self.y = msg.pose.pose.position.y
        alpha = 0.2  
        raw_v = msg.twist.twist.linear.x
        self.current_v = alpha * raw_v + (1 - alpha) * self.current_v #filtering velocity values

    def target_cb(self, msg): 
        self.target_v = msg.data

    def steer_cb(self, msg):
        steering_deg = np.clip(msg.data, -GAZEBO_STEERING_LIMIT, GAZEBO_STEERING_LIMIT)
        self.steering_rad = math.radians(steering_deg)

    def publish_throttle(self, throttle):
        self.throttle_pub.publish(Float32(data=float(throttle)))
        if self.cmd_vel_pub is None:
            return

        command = Twist()
        if self.steering_rad is not None:
            command.linear.x = float(np.clip(throttle, 0.0, 1.0)) * GAZEBO_MAX_SPEED
            command.angular.z = (
                command.linear.x * math.tan(self.steering_rad) / GAZEBO_WHEELBASE
            )
        self.cmd_vel_pub.publish(command)

    def gazebo_speed_command(self, target_v, error, dt):
        speed_rate = 0.0
        if self.last_gazebo_speed is not None:
            speed_rate = (self.current_v - self.last_gazebo_speed) / dt
        self.last_gazebo_speed = self.current_v

        baseline = target_v + GAZEBO_KP * error - GAZEBO_KD * speed_rate
        integral = float(np.clip(self.integral_error + error * dt, -2.0, 2.0))
        candidate = baseline + GAZEBO_KI * integral
        # Integrate inside the limits or when the error drives the command back in range.
        if (
            0.0 <= candidate <= GAZEBO_MAX_SPEED
            or (candidate > GAZEBO_MAX_SPEED and error < 0.0)
            or (candidate < 0.0 and error > 0.0)
        ):
            self.integral_error = integral

        return float(np.clip(
            baseline + GAZEBO_KI * self.integral_error, 0.0, GAZEBO_MAX_SPEED
        ))

    def path_cb(self, msg):
        # Extract the final waypoint from the path
        if len(msg.poses) > 0:
            self.final_point = msg.poses[-1].pose.position

    def stop_cb(self, msg):
        self.stop_signal = bool(msg.data > 0.5)
        if self.stop_signal:
            self.get_logger().info("🛑 Stop signal received! Cutting throttle.")
            # Stop by publishing 0 throttle
            self.publish_throttle(0.0)
            
            # Reset integral and last error to prevent overshoot
            self.integral_error = 0.0
            self.last_error = 0.0
            self.last_gazebo_speed = None
      
            if self.resume_timer is not None:   #start a timer to auto-resume
                self.resume_timer.cancel()
            self.resume_timer = threading.Timer(self.resume_delay, self.resume_after_stop)
            self.resume_timer.start()

    def resume_after_stop(self):
        self.stop_signal = False
        self.get_logger().info("✅ Resuming motion after stop signal.")


    def control_loop(self):
        current_time = self.get_clock().now().nanoseconds / 1e9
        dt = current_time - self.last_time
        self.last_time = current_time

        if dt <= 0.0:
            return

        throttle = 0.0
        error = 0.0

        target_v = self.target_v
        should_stop = self.stop_signal
        if not should_stop and self.final_point is not None:
            distance = math.hypot(self.final_point.x - self.x, self.final_point.y - self.y)
            if distance < STOP_TOLERANCE:
                self.get_logger().info("🏁 End reached: Cutting throttle")
                should_stop = True
        if should_stop:
            target_v = 0.0

        if self.cmd_vel_pub is not None:
            if not math.isfinite(target_v) or target_v <= 0.0 or self.steering_rad is None:
                target_v = 0.0
                self.integral_error = 0.0
                self.last_gazebo_speed = None
            else:
                target_v = min(target_v, GAZEBO_MAX_SPEED)
                error = target_v - self.current_v
                self.velocity_errors.append(error)
                speed_command = self.gazebo_speed_command(target_v, error, dt)
                throttle = speed_command / GAZEBO_MAX_SPEED
        elif not should_stop:
            error = target_v - self.current_v
            self.velocity_errors.append(error)
            self.integral_error = np.clip(self.integral_error + error * dt, -2.0, 2.0)
            p_term = KP * error
            i_term = KI * self.integral_error
            d_term = KD * (error - self.last_error) / dt
            self.last_error = error
            throttle = np.clip(p_term + i_term + d_term, -1.0, MAX_THROTTLE)

        # Publish throttle and log data
        self.publish_throttle(throttle)

        with self.lock:
            self.time_log.append(current_time)
            self.target_log.append(target_v)
            self.actual_log.append(self.current_v)
            self.error_log.append(error)

            self.time_log = self.time_log[-MAX_LOG_LEN:]
            self.target_log = self.target_log[-MAX_LOG_LEN:]
            self.actual_log = self.actual_log[-MAX_LOG_LEN:]
            self.error_log = self.error_log[-MAX_LOG_LEN:]

        rmse = np.sqrt(np.mean(np.square(self.velocity_errors[-50:]))) if self.velocity_errors else 0.0
        self.get_logger().info(f"V: {self.current_v:.2f} | Target: {target_v:.2f} | RMSE: {rmse:.3f}")


    def live_plot_thread(self):
        plt.ion()
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6))
        while rclpy.ok():
            with self.lock:
                if len(self.time_log) > 1:
                    ax1.clear()
                    ax2.clear()
                    ax1.plot(self.time_log, self.target_log, label="Target Speed")
                    ax1.plot(self.time_log, self.actual_log, label="Actual Speed")
                    ax1.set_ylabel("Speed (m/s)")
                    ax1.legend()
                    ax1.grid()
                    ax2.plot(self.time_log, self.error_log, color='r')
                    ax2.set_ylabel("Error (m/s)")
                    ax2.grid()
            plt.pause(0.1)
        plt.show()

def main(args=None):
    rclpy.init(args=args)
    rclpy.spin(PIDController())
    rclpy.shutdown()
