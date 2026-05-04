import rclpy
import signal
from rclpy.node import Node
from ackermann_msgs.msg import AckermannDriveStamped
from std_msgs.msg import Bool
from typing import Any, Optional


class DriveControlNode(Node):
    """
    DriveControlNode class acts as the direct point of contact to the vehicle, subscribing to other node to get information on Wall Following/Gap Following and AEB; and deciding what to prioritise to send signal to the vehicle.

    State machine:
        DRIVING: normal operation, forwards driver commands to /drive
        BRAKING: AEB active, publishes brake/rollback commands
                   transitions back to DRIVING when:
                     1. the minimum braking duration has elapsed, AND
                     2. the safety node reports no obstacle (signal = False)
    """

    def __init__(self) -> None:
        """
        Initialize the drive control node.

        """

        super().__init__("drive_control_node")

        # Parameters in this node
        params = {
            "driver": 'wall_follow',
            "config_lidar.safety": True,
            "config_lidar.wall_follow": True,
            "config_lidar.gap_follow": True,
            "aeb_rollback.use": True,
            "aeb_rollback.back_v": 0.8,
            "aeb_rollback.factor": 3,
            "aeb_rollback.duration": 1.5,   
        }

        # Declare all parameters
        for name, default in params.items():
            self.declare_parameter(name, default)

        self.config = {
            # True: Lidar, False: Camera
            "safety": self.get_param("config_lidar.safety"),
            "wall_follow": self.get_param("config_lidar.wall_follow"),
            "gap_follow": self.get_param("config_lidar.gap_follow"),
        }

        self.drive_topic = "/drive"
        self.gap_follow_topic = "/gap_follow" if self.config["gap_follow"] else "/gap_follow_cam"
        self.wall_follow_topic = "/wall_follow" if self.config["wall_follow"] else "/wall_follow_cam"
        self.safety_topic = "/safety" if self.config["safety"] else "/safety_cam"

        # Pub/Subscriptions
        self.drive_pub = self.create_publisher(
            AckermannDriveStamped,
            self.drive_topic,
            10
        )
        self.gap_follow_sub = None
        self.wall_follow_sub = None

        if self.get_param("driver") == 'gap_follow':
            self.gap_follow_sub = self.create_subscription(
                AckermannDriveStamped,
                self.gap_follow_topic,
                self.gf_callback,
                10,
            )
        else:
            self.wall_follow_sub = self.create_subscription(
                AckermannDriveStamped,
                self.wall_follow_topic,
                self.wf_callback,
                10,
            )

        self.aeb_sub = self.create_subscription(
            Bool,
            self.safety_topic,
            self.aeb_callback,
            10,
        )

        self.state = 'DRIVING'

        # ROS time in seconds when BRAKING state was entered (reset each entry)
        self.braking_start_time = None

        # Most recent value received from the safety topic
        self.last_safety_signal = False

        self.msg = None
        self.epsilon = 0.00001

        # AEB rollback parameters
        self.aeb_rollback = self.get_param("aeb_rollback.use")
        self.aeb_back_v_init = self.get_param("aeb_rollback.back_v")   # initial rollback speed
        self.aeb_back_v = self.aeb_back_v_init                          # decayed each tick
        self.aeb_factor = self.get_param("aeb_rollback.factor")
        self.braking_duration = self.get_param("aeb_rollback.duration")
        self.shutdown_requested = False

        # Align steering on startup
        align_cmd = AckermannDriveStamped()
        align_cmd.drive.speed = float(0.0)
        align_cmd.drive.steering_angle = float(0.0)
        self.drive_pub.publish(align_cmd)
        self.log_("Aligned")


    def publish_stop_command(self) -> None:
        """
        Publish a zero-speed, zero-steering command to safely stop the car.
        """
        stop_cmd = AckermannDriveStamped()
        stop_cmd.drive.speed = 0.0
        stop_cmd.drive.steering_angle = 0.0
        self.drive_pub.publish(stop_cmd)
        self.log_("Published stop command because of shutdown request")


    def request_shutdown(self, reason: str) -> None:
        """
        Request a safe shutdown by publishing a final stop command exactly once.

        Args:
            reason (str): why shutdown was requested (for logging)
        """
        if self.shutdown_requested:
            return
        self.shutdown_requested = True
        self.log_(f"Shutdown requested: {reason}")
        self.publish_stop_command()

    def get_param(self, name: str) -> Any:
        """
        Get the parameter and assign the value from the config file

        Args:
            name (str): name of the parameter

        Returns:
            Any: the value to return from the config file. Type Any because there can be any type to import.
        """
        res = self.get_parameter(name).value
        self.log_(f"{name} = {res}")
        return res

    def log_(self, msg: str) -> None:
        """
        Function to print debugging logs on terminal, mostly to have a clean way to log

        Args:
            msg (str): message to log on terminal
        """
        return
        self.get_logger().info(msg + "\n")
        

    def now_sec(self) -> float:
        """
        Return current ROS time in seconds.

        Returns:
            float: current time in seconds
        """
        return self.get_clock().now().nanoseconds * 1e-9

    def gf_callback(self, msg: AckermannDriveStamped) -> None:
        """
        Callback for Gap Following algorithm, pipelining msg from the algorithm node to /drive.
        Only forwards the command when the state machine is in DRIVING state.

        Args:
            msg (AckermannDriveStamped): message with speed to steer angle from gap_follow_node topic
        """
        if self.state == 'DRIVING':
            self.msg = msg
            self.log_(f"v = {msg.drive.speed} ang = {msg.drive.steering_angle}")
            self.drive_pub.publish(self.msg)

    def wf_callback(self, msg: AckermannDriveStamped) -> None:
        """
        Callback for Wall Following algorithm, pipelining msg from the algorithm node to /drive.
        Only forwards the command when the state machine is in DRIVING state.

        Args:
            msg (AckermannDriveStamped): message with speed to steer angle from wall_follow_node topic
        """
        if self.state == 'DRIVING':
            self.msg = msg
            self.log_(f"speed = {msg.drive.speed} steer = {msg.drive.steering_angle}")
            self.drive_pub.publish(self.msg)

    def aeb_callback(self, msg: Bool) -> None:
        """
        Callback for AEB (Automatic Emergency Braking) status updates.

        State machine transitions:
          DRIVING to BRAKING : safety signal is True
          BRAKING to DRIVING : braking duration elapsed AND safety signal is False

        Args:
            msg (Bool): Boolean message indicating current obstacle status from safety topic
        """
        self.last_safety_signal = bool(msg.data)

        if self.state == 'DRIVING':
            if self.last_safety_signal:
                # Obstacle detected, enter BRAKING
                self.state = 'BRAKING'
                self.braking_start_time = self.now_sec()
                self.aeb_back_v = self.aeb_back_v_init  # reset rollback speed for this stop
                self.set_aeb()

        elif self.state == 'BRAKING':
            now = self.now_sec()
            timer_elapsed = (now - self.braking_start_time) >= self.braking_duration

            if timer_elapsed and not self.last_safety_signal:
                # Safe to drive again, return to DRIVING
                self.state = 'DRIVING'
                self.braking_start_time = None
            else:
                # Still braking
                self.set_aeb()


    def set_aeb(self) -> None:
        """
        Executing AEB by sending stop/rollback signal to /drive topic.
        Called every tick while in BRAKING state.
        """
        msg = AckermannDriveStamped()
        if self.aeb_rollback:
            msg.drive.speed = -self.aeb_back_v
            if self.aeb_back_v <= self.epsilon:
                self.aeb_back_v = 0.0
            else:
                self.aeb_back_v = (self.aeb_back_v) ** (self.aeb_factor)
        else:
            msg.drive.speed = 0.0

        msg.drive.steering_angle = 0.0
        self.drive_pub.publish(msg)


def main(args=None) -> None:
    """
    Main function to initialize and spin the drive control node. Run until shut down

    Args:
        args (None): command line arguments, not used and defaulted to None
    """

    rclpy.init(args=args)
    node = DriveControlNode()

    def _handle_signal(signum: int, _frame: Optional[object]) -> None:
        """Handle shutdown signals (e.g., SIGINT, SIGTERM) by requesting a safe shutdown of the node.
        Args:
            signum (int): The signal number received.
            _frame (Optional[object]): The current stack frame (not used).
        """
        # convert numeric signal to a readable name for logs (e.g., 2 -> SIGINT).
        signal_name = signal.Signals(signum).name
        # always request a safe vehicle stop before shutting ROS down.
        node.request_shutdown(signal_name)
        node.log_(f"Received signal {signal_name}, initiating shutdown...")
        if rclpy.ok():
            rclpy.shutdown()

    # save and replace SIGINT so Ctrl+C follows the node's safe shutdown path.
    previous_sigint = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, _handle_signal)

    previous_sigterm = None
    if hasattr(signal, "SIGTERM"):
        # install SIGTERM handler when available
        previous_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, _handle_signal)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        # request shutdown and send drive stop command on keyboard interrupt, then proceed with cleanup
        node.request_shutdown("KeyboardInterrupt")
        node.log_(f"Received keyboard interrupt, initiating shutdown...")
    finally:
        # ensure a stop command is sent even on unexpected exits.
        node.request_shutdown("main-finally")
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

        # restore original process signal handlers before returning from main.
        signal.signal(signal.SIGINT, previous_sigint)
        if previous_sigterm is not None and hasattr(signal, "SIGTERM"):
            signal.signal(signal.SIGTERM, previous_sigterm)


if __name__ == "__main__":
    """
    Entry point of this module
    """
    main()