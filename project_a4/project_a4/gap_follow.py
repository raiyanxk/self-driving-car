import rclpy
from rclpy.node import Node

from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from ackermann_msgs.msg import AckermannDriveStamped
from std_msgs.msg import Bool
import numpy as np
from sensor_msgs.msg import Image
import cv2 
from ultralytics import YOLO
from pathlib import Path
from project_a4.data import get_rgb
from cv_bridge import CvBridge


class GapFollowNode(Node):
    """
    GapFollowNode class implements Gap Following algorithm using Lidar, integrated with driving signals pipeline and behaviours. 
    """

    def __init__(self, simulation: bool = False) -> None:
        """
        Initialize the gap following node.

        Args: 
            simulation (bool): indicating if simulation is running, which uses a different set of preturned parameters. Defaulted to False
        """
        
        super().__init__("gap_follow_node")

        self.sim = simulation

        # Topics
        self.scan_topic = "/scan"     
        self.gap_follow_topic = "/gap_follow"
        self.aeb_enabler_topic = "/aeb_enabler"
        if self.sim:
            self.odom_topic = "/ego_racecar/odom"
        else:
            self.odom_topic = "/odom"
        self.cam_img_topic = "/camera/color/image_raw"

        # Laserscan subscriber
        self.scan_sub = self.create_subscription(
            LaserScan,
            self.scan_topic,
            self.laserscan_callback,
            10,
        )

        # Gap Following publisher
        self.gf_sub = self.create_publisher(
            AckermannDriveStamped,
            self.gap_follow_topic,
            10,
        )

        # AEB-enabler publisher
        self.aeb_enabler_pub = self.create_publisher(
            Bool,
            self.aeb_enabler_topic,
            10,
        )

        # Subscriber for odometry readings
        self.odom_sub = self.create_subscription(
            Odometry,
            self.odom_topic,
            self.odom_callback,
            10
        )

        # RGB image subscriber
        self.rgb_sub = self.create_subscription(
            Image,
            self.cam_img_topic,
            self.rgb_callback,
            10,
        )
        # Bridge between ROS2 Image and python processable img (rbg and depth)
        self.bridge = CvBridge()

        if self.sim: 
            self.rgb_timer = self.create_timer(0.05, self.rgb_callback_timer)

        # Tuneabel Algorithm paramters
        self.max_range = 5.0           # Maximum range
        self.disparity_ratio = 2.0      # Used for detecting disparities (any distance that is > disparity_ration * neighbour ranges is a disparity)
        self.speed_cmd = {              # Speed parameters
            "start": 0.8,
            "max": 0.8,
            "min": 0.8, 
        }
        self.speed_opt = {              # Speed optimization
            "interval": 1,                 # How oftern speed is optimized
            "up": 2.0,                     # Speed up ratio
            "down": 0.20,                   # Slow down ratio
            "faster": 1.7,                  # If this range is cleared, speed up
            "slower": 1.7,                  # If min_range is under this range, slow down
            "tunnel_vision": 120,           # 150 index of tunnel vision = 37.5 degrees
        }
        self.v = self.speed_cmd["start"]
        self.max_steer = 0.41887           # Maximum steering angle
        self.num_ignore = 200           # Number of rays to ignore when deciding steering angle, avoiding looking back

        self.rb = 0.40 if self.sim else 0.50               # Used for disparity extender to determine the "half width" of the car
        self.steer_ratio = 0.685                            # Scale down angle to avoid sharp turns 

        # Immutable parameters
        self.angle_min = -135.0     
        self.angle_max = 135.0
        self.angle_incr = 0.25
        self.n = 1080

        # Feedback loop tick, for interval updates
        self.tick = 590 if self.sim else 0 #3000 #590


        # The absolute path of the model is hardcoded to guarantee functionality on simulation and Jetson car
        # self.path = "/home/macos/sim_ws/src/Project_A4/project_a4/project_a4"
        self.path = "/home/jetson/f1tenth_ws/src/Project_A4/project_a4/project_a4"

        MODEL_PATH = self.path + "/project/models/run_2/best.pt"

        self.model = YOLO(str(MODEL_PATH))

        # Parameters for signal detections
        self.sign_params = {
            'thres': 800, 
            'last_detect': -1.0,
            'buffer': 0.1 if self.sim else 2.5,     # buffer time to wait between detections
            'state': '-1',
            'wait_dim': [-0.034, 3.2],              # [a,b]: time to wait = max(0.0, a*(dimension of bounding box) + b)
            'wait': [-1.0, -1.0],                   # [c,d]: c is the last time a detection was made; d is the amount of the time the system has to wait before another detection can take affect
            '0': {
                'name': 'NO_ENTRY',
                'max_ang': 0.41887,
                'speed': 0.50 if self.sim else 0.65,
                'buf_f': 0.45, 
                'buf_b': 0.80 if self.sim else 0.4,
                'safe_range': 1.0,
                'safe_consecutive': 100,
                'direction': -1,
                'point': 0,
            },
            '1': {
                'name': 'SLOW',
                'slow_factor': 0.75,
                'min_v': 0.65,
                'duration': 6.0,
                'start': -1.0,
            },
            '2': {
                'name': 'SPEED_LIMIT',
                'limit_v': 1.5 if self.sim else 1.0,
            }, 
            '3': {
                'name': 'STOP',
                'time': 7.0,
                'time_stop': -1,
            }, 
            '4': {
                'name': 'YIELD', 
                'phase': 0,
                'time': -1.0,
                'stop_dur': 3.0,
                'slow_dur': 4.0,
                'min_v': 0.65,
            },
        }

        # Properties for stopping function
        self.stop_props = {
            'time': -1,
            'start': -1
        }

        self.uturn = {
            'dur': 1.0, 
            'last': -1.0,
        }


        self.old_v = None

        self.NO_ENTRY = 0
        self.SLOW = 1
        self.SPEED_LIMIT = 2
        self.STOP = 3
        self.YIELD = 4

        self.track_w = None
        self.lidar_found = False

    def log_(self, msg: str) -> None: 
        """
        Function to print debugging logs on terminal, mostly to have a clean way to log.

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

        this_v = float(msg.twist.twist.linear.x)
        if not self.sim:
            this_v *= (-1.0)
        if this_v <= 0.0001: 
            self.v = self.speed_cmd["start"]

    def rgb_callback(self, msg: Image) -> None:
        """
        Callback function to get the immediate image from camera and use model to make predictions.

        Args:
            msg (Image): the Image message to unpack to colour img
        """
        
        if self.tick % 20 != 0:
            return
        img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')

        self.detect_signal(img)

    def rgb_callback_timer(self) -> None:
        """
        Callback timer function to get the RGB Images from recorded data and simulate signal detection. 
        """
        if not self.lidar_found: 
            return
    
        if self.sim:
            img = get_rgb(self.tick)
            if img is not None: 
                self.detect_signal(img)

    def detect_signal(self, img: np.ndarray) -> None: 
        """
        Detect NO_ENTRY, STOP, YIELD, SLOW, SPEED_LIMIT traffic signals in the image frame and set the driving state appropriately to the detected signs.

        Args: 
            img (np.ndarray): the image frame to detect signs in. 
        """
        if self.sign_params['state'] != '-1' and not self.sim: 
            return
        
        results = self.model.predict(
            source=img,  # BGR 
            imgsz=(480, 640),
            conf=0.6, #0.6
            device='cpu',
            verbose=False,
        )

        pred = None
        refined = False
        for box in results[0].boxes:
            x_c, y_c, w, h = box.xywh[0].tolist() if len(box.xywh.shape) > 1 else box.xywh.tolist()
            conf = float(box.conf[0])
            raw_cls = int(box.cls[0])

            x1 = int(max(0, x_c - w / 2))
            y1 = int(max(0, y_c - h / 2))
            x2 = int(min(img.shape[1], x_c + w / 2))
            y2 = int(min(img.shape[0], y_c + h / 2))

            # area threshold and largest box selection
            if w*h >= self.sign_params['thres'] and (pred is None or w*h >= pred['w']*pred['h']):
                crop = img[y1:y2, x1:x2]
                refined_cls = self.refine_sign_prediction(crop, raw_cls, conf) if refined else raw_cls
                pred = {
                    'x_c': x_c,
                    'y_c': y_c,
                    'w': w,
                    'h': h,
                    'conf': conf,
                    'cls': str(refined_cls),
                    'raw_cls': str(raw_cls),
                }
                self.log_("Predicting with confidence: " + str(conf))

        if self.sim: 
            self.view_mat(img, pred)
        

        if pred is not None: 
            self.sign_params['state'] = pred['cls']
            dim = max(pred['w'], pred['h'])
            self.sign_params['wait'][0] = self.now_sec()
            self.sign_params['wait'][1] = max(
                0.0,
                self.sign_params['wait_dim'][0] * dim + self.sign_params['wait_dim'][1],
            )
        
            if pred['cls'] != pred['raw_cls']:
                self.log_(
                    f"SIGN DETECTED: tick {self.tick} {self.sign_params[pred['cls']]['name']} "
                    f"(corrected from {self.sign_params[pred['raw_cls']]['name']}, conf={pred['conf']:.2f}), "
                    f"wait for {self.sign_params['wait'][1]}"
                )
            else:
                self.log_(
                    f"SIGN DETECTED: tick {self.tick} {self.sign_params[pred['cls']]['name']}, "
                    f"wait for {self.sign_params['wait'][1]}"
                )


    def check_signal_buffer(self) -> bool: 
        """
        Check:
            - if the system is still in wait mode after detecting a signal
            - if the buffer time between 2 detections passes a certain threshold,
            
        Return True if both criteria are met, otherwise False. 
        """
        now = self.now_sec()

        # Check if the system is still in wait mode
        if self.sign_params['wait'][0] > 0 and now - self.sign_params['wait'][0] <= self.sign_params['wait'][1]: 
            return False
        
        self.sign_params['wait'] = [-1.0,-1.0]

        if self.sign_params['last_detect'] == -1:       # First signal detected
            return True 
        elif now - self.sign_params['last_detect'] < self.sign_params['buffer']:        # If time buffer is within than required buffer 
            self.sign_params['state'] = '-1'
            return False
        else: 
            return True


    def laserscan_callback(self, scan: LaserScan) -> None:
        """
        Callback function for subscribing to /scan by getting LaserScan data 
        and execute gap following algorithm

        Args: 
            scan (LaserScan): the LaserScan message containing range data from the scan topic
        """
        if not self.lidar_found:
           self.lidar_found = True
           self.log_(f"lidar found")

        self.tick += 1
    
        if self.sign_params['state'] == '0':
            if not self.check_signal_buffer(): 
                return

            # Get the range of rays, only get 1080 rays, and remove invalid values
            ranges = np.array(scan.ranges)
            ranges = ranges[:self.n]
            ranges[np.isinf(ranges) | (ranges > self.max_range)] = self.max_range

            self.execute_no_entry(ranges)
        elif self.sign_params['state'] == '3': 
            if not self.check_signal_buffer(): 
                return
            self.execute_stop(self.sign_params['3']['time'])
        else:

            # Get the range of rays, only get 1080 rays, and remove invalid values
            ranges = np.array(scan.ranges)
            ranges = ranges[:self.n]
            ranges[np.isinf(ranges) | (ranges > self.max_range)] = self.max_range

            # Get a copy to zero out the no-go zones
            ranges_copy = ranges.copy()
            
            def invalidate_no_go(idx: int) -> None: 
                """
                For an index, find radius of indices that corresponds to the width of the car and sets the ranges in that radius to 0, meaning the car can't go there

                Args: 
                    idx: index where the no-go is
                """  
                # Angle to avoid     
                alp = np.arctan(self.rb / float(ranges[idx]))  
                # Radius in indices
                radius = int(alp / float(scan.angle_increment))                              
                start = np.max([0, idx - radius])                                               
                end = np.min([self.n-1, idx + radius])   
                
                for j in range(start,end + 1):                                               # In our copied version of ranges, mark the blocked indices as having a distance of 0
                    ranges_copy[j] = 0.0
            
            # FTG Tweak 1: At every timestep, avoid the nearest obstacle
            min_idx_st = set()
            min_range = np.min(ranges)
            for i, r in enumerate(ranges):
                if r <= min_range + 0.01: 
                    min_idx_st.add(i)
            for i in min_idx_st:
                invalidate_no_go(i)
            
            # Avoiding the optimal direction is at the rear
            for j in range(self.n): 
                if j < self.num_ignore or j > self.n - self.num_ignore: 
                    ranges_copy[j] = 0.0


            # FTG Tweak 2: Use the Disparity Extender approach
            # Disparity detection algorithm
            i = 0
            while i < self.n:                
                this_range = ranges[i]       
                l = i - 1                    
                r = i + 1                    
                if (l >= 0 and (ranges[l] * self.disparity_ratio <= this_range)):
                    invalidate_no_go(l)
                if (r < self.n and (ranges[r] * self.disparity_ratio <= this_range)):
                    invalidate_no_go(r)  
                i+=1     


            # Find the middle of the safe zone
            deepest_idx = np.argmax(ranges_copy)
            deepest_range = float(ranges_copy[deepest_idx])

            i1 = deepest_idx
            i2 = deepest_idx
            # Look left
            while i1 < self.n and float(ranges_copy[i1]) >= deepest_range*0.8: 
                i1 += 1
            # Look right
            while i2 >= 0 and float(ranges_copy[i2]) >= deepest_range*0.8: 
                i2 -= 1
            # Find the middle of the zone
            deepest_idx = (i1 + i2) // 2
            deepest_range = float(ranges_copy[deepest_idx])
            
            # Angle the drive angle towards the deepest point
            steer_angle = scan.angle_min + deepest_idx * scan.angle_increment
            # Clamp the selected steering angle between the possible steering angles.
            steer_angle = max(-self.max_steer, min(self.max_steer, steer_angle))


            if self.sign_params['state'] == '1':
                if not self.check_signal_buffer(): 
                    return 
                self.execute_slow()
            elif self.sign_params['state'] == '4': 
                if not self.check_signal_buffer(): 
                    return
                self.execute_yield()
            else: 
                if self.sign_params['state'] == '2': 
                    self.execute_speed_lim()
                    self.sign_params['state'] = '-1'
                
                # Speed Optimization algorithm
                if self.tick % self.speed_opt["interval"] == 0:

                    # Calculate the tunnel vision indices
                    ts_start = int((self.n - self.speed_opt["tunnel_vision"])// 2)
                    ts_end = ts_start + self.speed_opt["tunnel_vision"]
                    steer_deg = np.degrees(steer_angle)

                    # The minimum range in tunnel vision
                    min_range = ranges[ts_start:ts_end+1].min() 

                    crit_1 = min_range >= self.speed_opt["faster"]
                    crit_2 = steer_deg < 6.5 and steer_deg > -6.5

                    # If "faster" is cleared, speed up; if "slower" clears, slow down
                    if crit_1 and crit_2:
                        self.v = min(self.v * self.speed_opt["up"], self.speed_cmd["max"])
                    else: 
                        self.v = max(self.v * self.speed_opt["down"], self.speed_cmd["min"])

            if self.v == 0.0: 
                steer_angle = 0.0

            # Publish drive command
            cmd = AckermannDriveStamped()
            cmd.drive.speed = float(self.v)
            cmd.drive.steering_angle = float(steer_angle) * self.steer_ratio
            self.gf_sub.publish(cmd)

                
    def execute_stop(self, time: int) -> None: 
        """
        Execute the STOP behaviour when a stop sign is detected.

        Args: 
            time (int): number of seconds the system has to stop for
        """
        if self.stop_props['time'] == -1:       # Start stopping 
            self.log_(f"Start stopping!")
            self.stop_props['time'] = time
            self.stop_props['start'] = self.now_sec()
            self.publish_gf(0.0, 0.0)
        else: 
            since_start = self.now_sec() - self.stop_props['start']
            if since_start <= float(self.stop_props['time']):       # Keep staying stopped if not time yet
                self.publish_gf(0.0, 0.0)
            else:       # Exiting stop mode
                self.log_(f"Stop stopping...")
                self.stop_props['time'] = -1
                self.stop_props['start'] = -1 
                self.sign_params['state'] = '-1'
                self.sign_params['last_detect'] = self.now_sec()
    

    def execute_no_entry(self, ranges: np.ndarray) -> None:
        """
        Execute the NO_ENTRY behaviour when a no entry sign is detected.

        Args: 
            ranges (np.ndarray): the ranges from lidar 
        """

        # Turn off aeb in place of U-turn
        self.publish_aebe(False)
        
        if self.sign_params['0']['direction'] == -1:    # Start U-turning by moving left foward
            self.log_("Start U-turning")
            self.publish_gf(0.0, 0.0)
            
            self.uturn['last'] = self.now_sec()
            self.track_w = 1.25 # ranges[180] + ranges[900]

            self.sign_params['0']['direction'] = 1
            a = self.sign_params['0']['max_ang'] 
            v = self.sign_params['0']['speed']
            self.publish_gf(v, a)
        elif self.sign_params['0']['direction'] == 1:       # Car is moving forward
            min_ahead = np.min(ranges[340:740])
            if min_ahead <= self.sign_params['0']['buf_f']: # Move backward if obstacle is too close ahead
                self.publish_gf(0.0, 0.0) 
                self.sign_params['0']['direction'] = 0
                self.sign_params['0']['point'] += 1
                now = self.now_sec()
                self.log_(f"Going backward... point = {self.sign_params['0']['point']}")
                self.uturn['last'] = now
            else:       # Keep moving forward if clear 
                a = self.sign_params['0']['max_ang'] 
                v = self.sign_params['0']['speed']
                self.publish_gf(v, a) 
        elif self.sign_params['0']['direction'] == 0:       # Car is moving backward
            min_ahead = np.min(ranges[340:740])
            if min_ahead >= self.track_w / 2.5:         # Move forward if the distance ahead is safe again
                self.publish_gf(0.0, 0.0) 
                self.sign_params['0']['direction'] = 1
                self.sign_params['0']['point'] += 1
                now = self.now_sec()
                self.log_(f"Going forward... point = {self.sign_params['0']['point']}")
                self.uturn['last'] = now
            else:           # Keep moving backward if not safe
                a = (-1.0) * self.sign_params['0']['max_ang'] 
                v = (-1.0) * self.sign_params['0']['speed']
                self.publish_gf(v, a) 
    
        if self.sign_params['0']['point'] >= 3:         # After 3 points turn consider U-turn completion

            # Safe when the ranges ahead is clear of `safe_range` distance, with `safe_consecutive` consecutive rays
            mask = (ranges[410:670] >= self.sign_params['0']['safe_range']).astype(int)
            kernel = np.ones(self.sign_params['0']['safe_consecutive'], dtype=int)
            is_safe = np.any(np.convolve(mask, kernel, mode='valid') >= self.sign_params['0']['safe_consecutive'])
        
            if is_safe:
                self.publish_gf(0.0, 0.0)
                self.sign_params['state'] = '-1'
                self.uturn['last'] = -1.0
                self.sign_params['0']['direction'] = -1
                self.sign_params['0']['point'] = 0
                self.sign_params['last_detect'] = self.now_sec()
                self.log_(f"done u turn at tick {self.tick}, at time = {self.sign_params['last_detect']}")

                # Turn AEB back on
                self.publish_aebe(True)
                return    
    

    def execute_slow(self) -> None: 
        """
        Execute the SLOW behaviour when a slow sign is detected.
        """
        if self.sign_params['1']['start'] == -1.0:      # Start slowing down
            self.log_(f"Start slowing down")
            self.sign_params['1']['start'] = self.now_sec()
            self.v = max(self.v * self.sign_params['1']['slow_factor'], self.sign_params['1']['min_v'])
        elif self.now_sec() - self.sign_params['1']['start'] >= self.sign_params['1']['duration']:      # Stop slowing down and restore original speed 
            self.log_(f"Stop slowing down")
            self.sign_params['state'] = '-1'
            self.sign_params['last_detect'] = self.now_sec()
            self.sign_params['1']['start'] = -1.0
        else:       # Maintain slow-down velocity
            self.v = max(self.v * self.sign_params['1']['slow_factor'], self.sign_params['1']['min_v'])
            

    def execute_speed_lim(self) -> None:
        """
        Execute the SPEED_LIMIT behaviour when a speed limit sign is detected.
        """ 
        self.speed_cmd["max"] = self.sign_params['2']['limit_v']
        self.speed_cmd["min"] = self.sign_params['2']['limit_v']
        self.v = self.sign_params['2']['limit_v']


    def execute_yield(self) -> None: 
        """
        Execute the YIELD behaviour when a yield sign is detected.
        """ 
        if self.sign_params['4']['phase'] == 0: # Start stop phase
            self.v = 0.0
            self.log_("stop")
            self.sign_params['4']['phase'] = 1
            self.sign_params['4']['time'] = self.now_sec()
        elif self.sign_params['4']['phase'] == 1: # In stop phase
            self.v = 0.0
            now = self.now_sec()
            diff = now - self.sign_params['4']['time']
            if diff >= self.sign_params['4']['stop_dur']:       # Start slow phase
                self.log_("start slow")
                self.sign_params['4']['phase'] = 2
                self.sign_params['4']['time'] = now
        else:   # In slow phase
            if self.speed_cmd["max"] != self.sign_params['4']['min_v']: 
                self.old_v = self.speed_cmd["max"]
            self.speed_cmd["max"] = self.sign_params['4']['min_v']
            self.speed_cmd["min"] = self.sign_params['4']['min_v']
            self.v = self.sign_params['4']['min_v']
            now = self.now_sec()
            diff = now - self.sign_params['4']['time']
            if diff >= self.sign_params['4']['slow_dur']:       # Restore original speed
                self.log_("restore")
                self.sign_params['4']['phase'] = 0
                self.sign_params['4']['time'] = -1.0
                self.sign_params['state'] = '-1'
                self.sign_params['last_detect'] = self.now_sec()
                self.speed_cmd["max"] = self.old_v
                self.speed_cmd["min"] = self.old_v

   
    def publish_gf(self, v: float, a: float) -> None: 
        """
        Makes a publishing signal to the "/gap_follow" topic with a specified velocity and steering angle

        Args:
            v (float): forward velocity to publish
            a (float): steering angle to publish
        """
        # Publish drive command
        cmd = AckermannDriveStamped()
        cmd.drive.speed = v
        cmd.drive.steering_angle = a
        self.gf_sub.publish(cmd)

    def publish_aebe(self, status: bool) -> None: 
        """
        Makes a publishing signal to the "/aeb_enabler" topic with a specified status

        Args:
            status (bool): A boolean whether to turn on/off the AEB, True means on and vice and False means off. 
        """    
        # Publish AEB enabler command
        cmd = Bool()
        cmd.data = bool(status)
        self.aeb_enabler_pub.publish(cmd)



    def now_sec(self) -> float:
        """
        Get the current ROS time in seconds.
        
        Returns: 
            float: current time in seconds
        """
        return self.get_clock().now().nanoseconds * 1e-9

    def view_mat(
        self,
        mat: np.ndarray,
        pred: dict = None
    ) -> None:
        """
        View depth image and show pixel value when hovering. This is used for debugging. 

        Args:
            mat (np.ndarray): matrix to view
            pred (dict): the prediction from the model which contains information about the bounding box

        """

        window = "Colorized Depth Map"

        img = mat.copy()

        if pred is not None:
            x_c, y_c = pred['x_c'], pred['y_c']
            w, h = pred['w'], pred['h']

            x1 = int(x_c - w / 2)
            y1 = int(y_c - h / 2)
            x2 = int(x_c + w / 2)
            y2 = int(y_c + h / 2)

            # Draw red bounding box
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)

            # Label text 
            label = self.sign_params[pred['cls']]['name']
            label = f"{label} ({pred['conf']:.2f}) dim={max(int(w),int(h))}"

            # Put text above box
            cv2.putText(
                img,
                label,
                (x1, max(y1 - 10, 0)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                2
            )

            cv2.imshow(window, img)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        else: 
            cv2.imshow(window, img)
            cv2.waitKey(1)


    def is_yellow_diamond(self, crop: np.ndarray, min_yellow_ratio: float = 0.12) -> bool:
        """
        Return True if the cropped sign image looks like a yellow diamond.

        Args:
            crop (np.ndarray): BGR image crop from the original frame
            min_yellow_ratio (float): minimum fraction of yellow pixels required

        Returns:
            bool: True if detect region is similar to the SLOW sign, False otherwise
        """
        if crop is None or crop.size == 0:
            return False

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

        # Range of colour to detect sign
        lower_yellow = np.array([10, 100, 130], dtype=np.uint8)
        upper_yellow = np.array([25, 255, 255], dtype=np.uint8)

        mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
        yellow_ratio = np.count_nonzero(mask) / mask.size

        if yellow_ratio < min_yellow_ratio:
            self.log_(f"Not yellow enough")
            return False

        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        if not contours:
            self.log_(f"No contours found")
            return False

        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)

        if area < 100:
            self.log_(f"Contour area too small: {str(area)}")
            return False

        peri = cv2.arcLength(largest, True)
        approx = cv2.approxPolyDP(largest, 0.04 * peri, True)

        # A diamond should look like a 4-sided polygon
        if len(approx) != 4:
            self.log_("Not diamond")
            return False

        rect = cv2.minAreaRect(largest)
        (_, _), (w, h), angle = rect

        if w <= 1 or h <= 1:
            self.log_(f"Invalid diamond dimensions: {w} x {h}")
            return False

        # Diamond is roughly a rotated square
        aspect_ratio = min(w, h) / max(w, h)
        if aspect_ratio < 0.7:
            self.log_(f"Aspect ratio too extreme: {aspect_ratio}")
            return False

        angle = abs(angle)

        # Rotated enough to not just be an upright rectangle
        res = 15 <= angle <= 75
        if not res:
            self.log_(f"Angle not diamond-like: {angle}")
        return res


    def refine_sign_prediction(self, crop: np.ndarray, cls_id: int, conf: float) -> int:
        """
        Refine YOLO prediction using color/shape logic.

        If a crop looks like a yellow diamond, classify it as SLOW.
        We only apply this correction to the likely confusion classes
        or lower-confidence predictions.

        Args: 
            crop (np.ndarray): the cropped bounding box region
            cls_id (int): the original class ID from the model
            conf (float): confidence from the model 
        
        Returns: 
            int: refined class ID

        """
        if crop is None or crop.size == 0:
            self.log_(f"crop is empty, cannot refine")
            return cls_id

        if cls_id in [self.STOP, self.YIELD, self.SLOW] or conf < 0.75:
            if self.is_yellow_diamond(crop):
                return self.SLOW

        return cls_id


def main(args=None) -> None:
    """
    Main function to initialize and spin the gap following node with lidar. Run until shut down

    Args: 
        args (None): command line arguments, not used and defaulted to None   
    """

    # Run the node if gap_follow is True, otherwise don't. This is for performance
    gap_follow = True
    if not gap_follow: 
        return 
    
    rclpy.init(args=args)
    node = GapFollowNode(simulation=False)
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()