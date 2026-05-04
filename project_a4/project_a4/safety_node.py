import rclpy
from rclpy.node import Node

from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool
import numpy as np
from typing import Any


class SafetyNode(Node):
    """
    SafetyNode class implements Automatic Emergency Braking (AEB) based on Time-To-Collision (TTC)
    using LIDAR and odometry data.
    """
    def __init__(self) -> None:
        """
        Initializes the safety node with AEB (Automatic Emergency Braking) functionality.

        """

        super().__init__("safety_node")

        # Parameters in this node
        params = {
            "use": True,
            "sim": True,
            "ttc_threshold.sim": 0.9,
            "ttc_threshold.lab": 0.9,
            "aeb_code": 1,
            "peripheral.num_idx": 450,
            "peripheral.ratio": 2.2,
            "dist_aeb.vis": 50,
            "dist_aeb.dist": 0.7,
        }

        # Declare all parameters
        for name, default in params.items():
            self.declare_parameter(name, default)

        self.sim = self.get_param("sim")
        # Topics
        self.lidar_topic = "/scan"
        if self.sim:
            self.odom_topic = "/ego_racecar/odom"
        else:
            self.odom_topic = "/odom"
        self.safety_topic = "/safety"
        self.aeb_enabler_topic = "/aeb_enabler"


        self.v = 0.0        # Speed
        if self.sim:
            self.ttc_threshold = self.get_param("ttc_threshold.sim")
        else:
            self.ttc_threshold = self.get_param("ttc_threshold.lab")

        self.epsilon = 0.000001
        self.n = 1080
        self.angle_min_deg = -135.0
        self.angle_max_deg = 135.0
        self.angle_incr = 0.25


        self.dist_aeb = {
            "vis": self.get_param("dist_aeb.vis"),
            "dist": self.get_param("dist_aeb.dist"),
        }

        # Subscriber for LIDAR readings
        self.scan_sub = self.create_subscription(
            LaserScan,
            self.lidar_topic,
            self.laserscan_callback,
            10
        )

        # Subscriber for odometry readings
        self.odom_sub = self.create_subscription(
            Odometry,
            self.odom_topic,
            self.odom_callback,
            10
        )

        # Subscriber for AEB enabler topic
        self.aeb_enabler_sub = self.create_subscription(
            Bool,
            self.aeb_enabler_topic,
            self.aebe_callback,
            10
        )

        # AEB status topic
        self.aeb_pub = self.create_publisher(
            Bool,
            self.safety_topic,
            10
        )

        # AEB hyperparameters
        # aeb_active is not latched — it reflects the current TTC result each scan
        self.aeb_active = False
        self.aeb_code = self.get_param("aeb_code")
        self.peripheral = {
            "num_idx": self.get_param("peripheral.num_idx"),
            "ratio": self.get_param("peripheral.ratio"),
        }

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
        self.get_logger().info(msg + "\n")

    def odom_callback(self, msg: Odometry) -> None:
        """
        Stores the current forward speed from odometry.

        Args:
            msg (Odometry): the Odometry message from which to extract forward speed
        """

        self.v = float(msg.twist.twist.linear.x)
        if not self.sim:
            self.v *= (-1.0)

    def laserscan_callback(self, msg: LaserScan) -> None:
        """
        Callback function for LIDAR readings: computes time-to-collision (TTC) for each beam
        and triggers emergency braking by stop publishing drive commands if TTC is below threshold.
        Publishes the *current* AEB status every scan — does not latch True indefinitely.

        Args:
            msg (LaserScan): the LaserScan message containing ranges
        """

        ranges = np.array(msg.ranges)
        ranges = ranges[:self.n]

        # Remove invalid readings
        ranges[np.isinf(ranges)] = msg.range_max
        ranges[np.isnan(ranges)] = msg.range_max
        
        # Calculate angles
        angles = np.linspace(msg.angle_min, msg.angle_max, self.n)

        dist_aeb_stat = False
        w = ranges.shape[0]
        start = (w - self.dist_aeb["vis"]) // 2
        end = start + self.dist_aeb["vis"]

        i = start
        while i <= end:
            if ranges[i] <= self.dist_aeb["dist"]:
                self.log_(f"Distance AEB triggered: {ranges[i]}")
                dist_aeb_stat = True
                self.publish_aeb(dist_aeb_stat)
                return
            i+=1
        if not dist_aeb_stat: 
            self.publish_aeb(dist_aeb_stat)

        # If the distance is cleared, execute normal AEB, otherwise staying braking
        # Calculate range rate
        rates = self.v * np.cos(angles)

        # Valid mask for rays we are interested in
        mask = (rates > 0.0) & \
               (~np.isnan(ranges)) & \
               (ranges > msg.range_min) & \
               (ranges < msg.range_max)

        if not np.any(mask):
            self.publish_aeb(True)
            return

        # Calculate TTC values and its minimum
        ttc = np.full(self.n, np.inf)
        ttc[mask] = ranges[mask] / (rates[mask])

        ttc = ttc[start:end]

        aeb_status = self.aeb_strat(self.aeb_code, ttc)

        # Publish current status — True or False depending on this scan
        self.publish_aeb(aeb_status)


    def publish_aeb(self, aeb_status: bool) -> None:
        """
        Updates the AEB state and publishes a boolean signal to
        the AEB topic to notify drive_control node.
        aeb_active reflects the *current* scan result and is not latched.

        Args:
            aeb_status (bool): Boolean flag indicating if the emergency brake should be engaged.
        """

        self.aeb_active = aeb_status
        aeb_msg = Bool()
        aeb_msg.data = bool(aeb_status)
        self.aeb_pub.publish(aeb_msg)

    def aeb_strat(self, code: int, ttc: np.ndarray) -> bool:
        """
        With the AEB strategy code, determines whether to trigger AEB. There are 3 possible startegies:
            - Naive AEB (code = 0): simply compares the min ttc to the ttc threshold, return True if lower.
            - Peripheral Scaling (code = 1): scales down the threshold on the peripheral within a certain number of indices.
            - Quadratic Scaling (code = 2): applies a quadratic formula on the ttc array.

        The non-naive strategies avoid over-sensitivity around corners and prioritise an straight-ahead obstacle.

        Args:
            code (int): AEB strategy code, in [0,1,2]
            ttc (np.ndarray): ttc arrays of the view the vehicle sees

        Returns:
            bool: True is AEB is triggered, False otherwise.
        """

        min_ttc = np.min(ttc)
        min_ttc_idx = np.argmin(ttc)
        aeb_status = False

        # Pass through if code = 0 (Naive)
        if code == 1:
            if min_ttc_idx < self.peripheral["num_idx"] or \
                    min_ttc_idx > self.n - self.peripheral["num_idx"]:
                min_ttc *= self.peripheral["ratio"]
        elif code == 2:
            min_ttc = (1.0 - (1.0/len(ttc) * min_ttc_idx)**2) * min_ttc

        aeb_status = min_ttc <= self.ttc_threshold
        if aeb_status:
            self.log_(f"SN: AEB at index {min_ttc_idx} at range {min_ttc}")

        return aeb_status
    

    def aebe_callback(self, msg: Bool) -> None: 
        """
        Callback for AEB (Automatic Emergency Braking) enabler status updates.

        Args:
            msg (Bool): Boolean message indicating current status of AEB enabler
        """
        stat = bool(msg.data)
        if not stat: 
            self.dist_aeb["dist"] = 0.0
        else: 
            self.dist_aeb["dist"] = self.get_param("dist_aeb.dist")



def main(args=None) -> None:
    """
    Main function to initialize and spin the safety node with Lidar. Run until shut down

    Args:
        args (None): command line arguments, not used and defaulted to None
    """
    
    rclpy.init(args=args)
    node = SafetyNode()

    # Shut down if this node is configured to not be used
    if node.get_param("use"):
        rclpy.spin(node)

    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    """
    Entry point for this module
    """
    main()