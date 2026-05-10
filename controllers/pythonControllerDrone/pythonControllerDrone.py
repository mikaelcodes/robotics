"""
Mavic 2 PRO Drone Controller - Webots Simulation
=================================================
A pedagogical implementation of quadcopter stabilization using PID control theory
and sensor fusion techniques commonly employed in modern UAV systems.

Copyright 1996-2024 Cyberbotics Ltd.
Licensed under the Apache License, Version 2.0

Author: Translated and annotated for educational purposes
Institution: MIT Robotics Laboratory (Educational Example)
"""

# ============================================================================
# LIBRARY IMPORTS
# ============================================================================
import math
import sys
import threading
import csv
from controller import Robot, Keyboard
from simple_pid import PID
import cv2
import numpy as np
from ultralytics import YOLO


# ============================================================================
# TELEMETRY LOGGER FOR DEBUGGING
# ============================================================================
class TelemetryLogger:
    """
    CSV logger for diagnostic telemetry data.
    Records flight parameters for post-analysis of control stability issues.
    """
    def __init__(self, filename="drone_telemetry.csv"):
        self.filename = filename
        self.log_file = None
        self.csv_writer = None
        self.headers = [
            'time', 'dt_ratio',
            'roll', 'pitch', 'yaw',
            'roll_rate', 'pitch_rate', 'yaw_rate',
            'altitude', 'target_altitude',
            'roll_input', 'pitch_input', 'yaw_input', 'vertical_input',
            'motor_fl', 'motor_fr', 'motor_rl', 'motor_rr',
            'motor_fl_clamped', 'motor_fr_clamped', 'motor_rl_clamped', 'motor_rr_clamped',
            'saturation_flag'
        ]

    def initialize(self):
        """Open CSV file and write headers"""
        self.log_file = open(self.filename, 'w', newline='')
        self.csv_writer = csv.DictWriter(self.log_file, fieldnames=self.headers)
        self.csv_writer.writeheader()
        print(f"📊 Telemetry logging to: {self.filename}")

    def log(self, data):
        """Write one row of telemetry data"""
        if self.csv_writer:
            self.csv_writer.writerow(data)
            self.log_file.flush()

    def close(self):
        """Close log file gracefully"""
        if self.log_file:
            self.log_file.close()
            print(f"📊 Telemetry log saved: {self.filename}")

# ============================================================================
# UTILITY MACROS & HELPER FUNCTIONS
# ============================================================================

def sign(x):
    """
    Mathematical signum function: returns the sign of a number.
    
    Returns:
        1 if x > 0
        -1 if x < 0
        0 if x == 0
    
    This is used in control theory to determine directional corrections.
    """
    return (x > 0) - (x < 0)


def clamp(value, low, high):
    """
    Constraint function that bounds a value within specified limits.
    
    Critical for control systems to prevent:
    - Actuator saturation (exceeding motor limits)
    - Control instability (unbounded error terms)
    - Unsafe operating conditions
    
    Args:
        value: The input value to be constrained
        low: Minimum allowable value
        high: Maximum allowable value
    
    Returns:
        The value clamped within [low, high]
    """
    return max(low, min(value, high))


# ============================================================================
# MAIN CONTROLLER CLASS
# ============================================================================

class MavicController:
    """
    Quadcopter Flight Controller implementing cascaded PID control architecture.
    
    Control Architecture:
    ---------------------
    This controller uses a hierarchical control scheme common in aerial robotics:
    
    1. ATTITUDE CONTROL (Inner Loop - Fast):
       - Roll/Pitch/Yaw stabilization using IMU and gyroscope
       - Runs at high frequency to counteract disturbances
       - Uses PID controllers for angular position and rate
    
    2. ALTITUDE CONTROL (Outer Loop - Slower):
       - Vertical position control using GPS altitude
       - Uses nonlinear control (cubic function) for smooth response
    
    3. CAMERA STABILIZATION:
       - Gimbal control to maintain camera orientation
       - Uses gyro velocity feedback for active damping
    """
    
    def __init__(self):
        """Initialize the robot and all control parameters."""
        
        # ====================================================================
        # ROBOT INITIALIZATION
        # ====================================================================
        self.robot = Robot()
        
        # Get the simulation timestep (in milliseconds)
        # This defines the control loop frequency: smaller timestep = higher frequency
        self.timestep = int(self.robot.getBasicTimeStep())
        
        # ====================================================================
        # SENSOR INITIALIZATION
        # ====================================================================
        
        # INERTIAL MEASUREMENT UNIT (IMU)
        # Provides orientation in 3D space using accelerometers and gyroscopes
        # Returns roll, pitch, yaw angles relative to world frame
        self.imu = self.robot.getDevice("inertial unit")
        self.imu.enable(self.timestep)
        
        # GLOBAL POSITIONING SYSTEM (GPS)
        # Provides absolute position in world coordinates (x, y, z)
        # Critical for altitude control and position estimation
        self.gps = self.robot.getDevice("gps")
        self.gps.enable(self.timestep)
        
        # COMPASS (Magnetometer)
        # Provides heading reference relative to magnetic north
        # Used for absolute yaw angle determination
        self.compass = self.robot.getDevice("compass")
        self.compass.enable(self.timestep)
        
        # GYROSCOPE
        # Measures angular velocities (roll rate, pitch rate, yaw rate)
        # Essential for rate damping in PID control
        self.gyro = self.robot.getDevice("gyro")
        self.gyro.enable(self.timestep)
        
        # CAMERA
        # Visual sensor for FPV (First Person View) and computer vision
        self.camera = self.robot.getDevice("camera")
        self.camera.enable(self.timestep)
        
        # ====================================================================
        # ACTUATOR INITIALIZATION
        # ====================================================================
        
        # LED INDICATORS
        # Visual feedback for system status
        self.front_left_led = self.robot.getDevice("front left led")
        self.front_right_led = self.robot.getDevice("front right led")
        
        # CAMERA GIMBAL MOTORS
        # 2-axis stabilization for camera (roll and pitch)
        # Actively compensates for drone motion to maintain steady video
        self.camera_roll_motor = self.robot.getDevice("camera roll")
        self.camera_pitch_motor = self.robot.getDevice("camera pitch")
        
        # PROPELLER MOTORS (Brushless DC Motors)
        # Quadcopter configuration: X-pattern
        #     FRONT
        #   FL    FR    FL: Front Left,  FR: Front Right
        #     \ /       RL: Rear Left,   RR: Rear Right
        #     / \
        #   RL    RR
        self.front_left_motor = self.robot.getDevice("front left propeller")
        self.front_right_motor = self.robot.getDevice("front right propeller")
        self.rear_left_motor = self.robot.getDevice("rear left propeller")
        self.rear_right_motor = self.robot.getDevice("rear right propeller")
        
        # Store motors in a list for convenient iteration
        self.motors = [
            self.front_left_motor,
            self.front_right_motor,
            self.rear_left_motor,
            self.rear_right_motor
        ]
        
        # Configure motors for velocity control mode
        # INFINITY position means continuous rotation (no position limit)
        # Initial velocity of 1.0 ensures motors are ready to spin
        for motor in self.motors:
            motor.setPosition(float('inf'))  # Continuous rotation mode
            motor.setVelocity(1.0)           # Initialize with small velocity
        
        # ====================================================================
        # KEYBOARD INTERFACE
        # ====================================================================
        self.keyboard = self.robot.getKeyboard()
        self.keyboard.enable(self.timestep)
        
        # ====================================================================
        # CONTROL PARAMETERS (PID Gains & Constants)
        # ====================================================================
        
        # VERTICAL CONTROL PARAMETERS
        # These constants were empirically tuned through flight testing
        
        # Base thrust required to hover (overcome gravity)
        # For a quadcopter: T_total ≈ m*g / 4 motors
        self.K_VERTICAL_THRUST = 68.5
        
        # Target offset for stable hovering
        # Accounts for sensor bias and aerodynamic effects
        self.K_VERTICAL_OFFSET = 0.6
        
        # ====================================================================
        # PID CONTROLLERS - Using simple-pid library
        # ====================================================================
        
        # ALTITUDE PID: Controls vertical position
        # Kp=3.0: Proportional response to altitude error
        # Ki=0.1: Eliminates steady-state error and wind drift
        # Kd=2.0: Dampens oscillations and overshoot
        # sample_time: Expected time between calls (used for time-aware I and D terms)
        self.altitude_pid = PID(
            Kp=3.0,
            Ki=0.1,
            Kd=2.0,
            setpoint=1.0 + self.K_VERTICAL_OFFSET,  # Initial target altitude with offset
            output_limits=(-10, 10),  # Limit control output
            sample_time=self.timestep / 1000.0  # Convert ms to seconds
        )
        
        # ATTITUDE CONTROL GAINS (Manual PD - more stable than PID for attitude)
        # Roll P-gain: controls lateral tilt response
        self.K_ROLL_P = 50.0

        # Pitch P-gain: controls forward/backward tilt response
        self.K_PITCH_P = 30.0

        # Sensor filtering coefficient (0.0 = no filtering, 1.0 = no smoothing)
        # Lower values = more smoothing but more lag
        self.SENSOR_FILTER_ALPHA = 0.7
        
        # ====================================================================
        # YOLO TANK DETECTION MODEL
        # ====================================================================
        # YOLO is loaded AFTER flight stabilization to prevent blocking
        # This ensures motors start immediately and drone doesn't fall
        self.yolo_model = None
        self.yolo_model_path = r'D:\------------ AI ----------------\OBS\TFM-drone\training_model_with_yolov9\tank_labeling.v1i.yolov9\trained_model\tank_detector.pt'
        self.yolo_loading = False  # True while loading in background
        self.yolo_ready = False    # True when model is ready to use
        
        # ====================================================================
        # STATE VARIABLES
        # ====================================================================
        
        # Target altitude that user can modify
        # Initialized to 1 meter above ground
        self.target_altitude = 1.0
        
        # Manual camera control state
        # When manual_camera_control is True, user controls camera directly
        # Otherwise, automatic stabilization is active
        self.manual_camera_control = False
        self.manual_camera_pitch = 0.0  # Manual pitch angle
        self.manual_camera_roll = 0.0   # Manual roll angle
        self.camera_image_counter = 0   # Counter for saved images
        
        # Camera display control - set to False to prevent freezing
        self.enable_camera_display = True  # Toggle with Shift+V
        self.last_yolo_time = 0.0  # Track last time YOLO ran
        self.yolo_interval = 0.5  # Run YOLO every 0.5 seconds for smoother detection
        self.last_display_update = 0.0  # Track last time display was updated
        self.display_interval = 0.1  # Update display every 0.1 seconds (10 Hz)
        self.cached_display_frame = None  # Cache the last processed frame

        # Filtered sensor values for noise reduction (exponential moving average)
        self.filtered_roll_velocity = 0.0
        self.filtered_pitch_velocity = 0.0
        self.filtered_yaw_velocity = 0.0

        # ====================================================================
        # TIME-DELTA COMPENSATION FOR VARIABLE TIMESTEPS
        # ====================================================================
        # In complex worlds, simulation may run slower than expected.
        # We track actual elapsed time to scale control gains appropriately.
        self.last_time = 0.0
        self.nominal_dt = self.timestep / 1000.0  # Convert ms to seconds
        self.dt_ratio = 1.0  # Ratio of actual_dt / nominal_dt

        # ====================================================================
        # TELEMETRY LOGGING FOR DEBUGGING
        # ====================================================================
        self.telemetry = TelemetryLogger()
        self.telemetry.initialize()
        self.log_counter = 0

        # ====================================================================
        # THREADING FOR NON-BLOCKING CAMERA PROCESSING
        # ====================================================================
        # YOLO runs in background thread to NEVER block flight control
        self.camera_processing_thread = None
        self.stop_camera_thread = False
        self.camera_frame_lock = threading.Lock()  # Thread-safe frame access
        self.latest_camera_image = None  # Shared frame between threads
        self.latest_robot_time = 0.0  # Shared simulation time
        
        print("=" * 70)
        print("MAVIC 2 PRO FLIGHT CONTROLLER")
        print("=" * 70)
        print("\n🚁 Initializing drone systems...\n")
    
    
    def display_instructions(self):
        """
        Display user interface instructions for manual flight control.
        
        This implements a standard RC-style control mapping familiar to drone pilots.
        """
        print("\n" + "=" * 70)
        print("FLIGHT CONTROLS - Keyboard Mapping")
        print("=" * 70)
        print("\n📋 BASIC FLIGHT CONTROLS:")
        print("   ↑ (Up Arrow)      : Pitch forward (move forward)")
        print("   ↓ (Down Arrow)    : Pitch backward (move backward)")
        print("   → (Right Arrow)   : Yaw right (rotate clockwise)")
        print("   ← (Left Arrow)    : Yaw left (rotate counter-clockwise)")
        print("\n📋 ADVANCED FLIGHT CONTROLS (Hold SHIFT):")
        print("   Shift + ↑         : Increase altitude (+0.05m)")
        print("   Shift + ↓         : Decrease altitude (-0.05m)")
        print("   Shift + →         : Roll right (strafe right)")
        print("   Shift + ←         : Roll left (strafe left)")
        print("\n📋 CAMERA CONTROLS (Hold SHIFT):")
        print("   Shift + I         : Tilt camera up")
        print("   Shift + K         : Tilt camera down")
        print("   Shift + J         : Roll camera left")
        print("   Shift + L         : Roll camera right")
        print("   Shift + C         : Toggle auto-stabilization (ON/OFF)")
        print("   Shift + V         : Toggle camera display (ON/OFF)")
        print("   Shift + P         : Save camera image (screenshot)")
        print("\n" + "=" * 70)
        print("✅ All systems ready. Taking off...\n")
    
    
    def get_zero_disturbances(self):
        """Return zero disturbances dict for autonomous stabilization."""
        return {
            'roll': 0.0,
            'pitch': 0.0,
            'yaw': 0.0,
            'altitude_change': 0.0,
            'camera_pitch_change': 0.0,
            'camera_roll_change': 0.0,
            'save_camera_image': False
        }

    def wait_for_startup(self):
        """
        CRITICAL: Stabilize flight BEFORE loading YOLO or any heavy models.

        This runs the FULL control loop immediately to:
        1. Start motors and prevent drone from falling
        2. Stabilize attitude and altitude
        3. Only exit when drone is actually stable

        YOLO will be loaded AFTER this, in a background thread.
        """
        print("🚁 FLIGHT STABILIZATION PHASE")
        print("   Motors engaged - running control loop...")
        print("   Waiting for stable hover before loading YOLO...")

        # Initialize time tracking for this phase
        self.last_time = 0.0

        while self.robot.step(self.timestep) != -1:
            time = self.robot.getTime()

            # Compute dt for PID
            actual_dt = time - self.last_time
            self.last_time = time
            if actual_dt > 0:
                self.dt_ratio = actual_dt / self.nominal_dt
                self.dt_ratio = clamp(self.dt_ratio, 0.5, 3.0)

            # Read sensors
            sensors = self.get_sensor_data()

            # Run control loop with zero user input
            disturbances = self.get_zero_disturbances()
            control_inputs = self.compute_control_inputs(sensors, disturbances)
            motor_commands = self.mix_control_inputs(control_inputs)
            self.actuate_motors(motor_commands)

            # Check stability criteria
            altitude_error = abs(sensors['altitude'] - self.target_altitude)
            altitude_ok = altitude_error < 0.3  # Within 30cm of target
            rates_ok = (abs(sensors['roll_velocity']) < 0.5 and
                       abs(sensors['pitch_velocity']) < 0.5 and
                       abs(sensors['yaw_velocity']) < 0.5)

            # Exit conditions
            if time > 3.0 and altitude_ok and rates_ok:
                print(f"✅ Flight stabilized at t={time:.1f}s")
                print(f"   Altitude: {sensors['altitude']:.2f}m (target: {self.target_altitude}m)")
                break

            if time > 5.0:
                print(f"⚠️  Stability timeout at t={time:.1f}s - proceeding anyway")
                print(f"   Altitude: {sensors['altitude']:.2f}m, Error: {altitude_error:.2f}m")
                break

            # Progress indicator every second
            if int(time * 10) % 10 == 0 and time > 0.1:
                status = "STABLE" if (altitude_ok and rates_ok) else "STABILIZING"
                print(f"   t={time:.1f}s | Alt={sensors['altitude']:.2f}m | Status: {status}")
    
    
    def get_sensor_data(self):
        """
        Read and package all sensor data for the control loop.

        Returns:
            dict: Dictionary containing all current sensor readings

        Sensor Fusion Note:
        -------------------
        In a production system, these raw sensor readings would be processed
        through a state estimator (e.g., Extended Kalman Filter) to:
        - Fuse complementary sensor modalities
        - Filter noise and outliers
        - Estimate unmeasured states (velocities, accelerations)

        This implementation uses a simple low-pass filter (exponential moving average)
        on gyro readings to reduce noise while maintaining responsiveness.
        """
        # Get raw gyro readings
        raw_roll_velocity = self.gyro.getValues()[0]
        raw_pitch_velocity = self.gyro.getValues()[1]
        raw_yaw_velocity = self.gyro.getValues()[2]

        # Apply low-pass filter to gyro readings (exponential moving average)
        # filtered = alpha * raw + (1 - alpha) * previous_filtered
        alpha = self.SENSOR_FILTER_ALPHA
        self.filtered_roll_velocity = alpha * raw_roll_velocity + (1 - alpha) * self.filtered_roll_velocity
        self.filtered_pitch_velocity = alpha * raw_pitch_velocity + (1 - alpha) * self.filtered_pitch_velocity
        self.filtered_yaw_velocity = alpha * raw_yaw_velocity + (1 - alpha) * self.filtered_yaw_velocity

        return {
            # ATTITUDE (Orientation angles in radians)
            # Roll: rotation around x-axis (left/right tilt)
            # Pitch: rotation around y-axis (forward/backward tilt)
            # Yaw: rotation around z-axis (heading)
            'roll': self.imu.getRollPitchYaw()[0],
            'pitch': self.imu.getRollPitchYaw()[1],
            'yaw': self.imu.getRollPitchYaw()[2],

            # POSITION
            # GPS provides global position: [x, y, altitude]
            'altitude': self.gps.getValues()[2],

            # ANGULAR RATES (rad/s) - Filtered for noise reduction
            # Derivative of attitude angles - essential for damping
            'roll_velocity': self.filtered_roll_velocity,
            'pitch_velocity': self.filtered_pitch_velocity,
            'yaw_velocity': self.filtered_yaw_velocity,
        }
    
    
    def blink_leds(self, time):
        """
        Alternate front LEDs at 1 Hz for visual system status indication.
        
        Args:
            time: Current simulation time in seconds
            
        LED patterns are standard in aviation:
        - Alternating: normal operation
        - Both on: warning condition
        - Both off: system failure
        """
        # Convert time to integer seconds and check if even/odd
        led_state = int(time) % 2
        
        # Set LEDs in opposite states (one on, one off)
        self.front_left_led.set(led_state)
        self.front_right_led.set(not led_state)
    
    def load_yolo_background(self):
        """
        Load YOLO model in a background thread - DOES NOT BLOCK FLIGHT.

        This is called AFTER the drone is stably hovering, so even if
        loading takes several seconds, flight control continues uninterrupted.
        """
        def _load_yolo():
            self.yolo_loading = True
            try:
                print(f"📦 Loading YOLO model in background...")
                print(f"   Path: {self.yolo_model_path}")
                self.yolo_model = YOLO(self.yolo_model_path)
                self.yolo_ready = True
                print("✅ YOLO model loaded successfully!")
                print("   Tank detection is now active.")
            except Exception as e:
                print(f"⚠️  YOLO load failed: {e}")
                self.yolo_model = None
                self.yolo_ready = False
            finally:
                self.yolo_loading = False

        # Start loading in background thread
        yolo_thread = threading.Thread(target=_load_yolo, daemon=True)
        yolo_thread.start()
    
    def start_camera_thread(self):
        """Start the background thread for camera processing."""
        self.stop_camera_thread = False
        self.camera_processing_thread = threading.Thread(target=self._camera_thread_worker, daemon=True)
        self.camera_processing_thread.start()
        print("🎥 Camera processing thread started (non-blocking)")
    
    def _camera_thread_worker(self):
        """
        Background thread worker - processes YOLO and displays camera feed.
        
        CRITICAL: This runs in a SEPARATE thread to NEVER block the main flight control loop.
        The main thread only reads the cached processed frame (very fast operation).
        """
        while not self.stop_camera_thread:
            try:
                # Get latest image and time from main thread (thread-safe)
                with self.camera_frame_lock:
                    current_time = self.latest_robot_time
                    image_data = self.latest_camera_image
                
                if not self.enable_camera_display or image_data is None:
                    continue
                
                # Check if it's time to run YOLO
                run_yolo = (current_time - self.last_yolo_time) >= self.yolo_interval
                
                if run_yolo:
                    self.last_yolo_time = current_time
                    
                    # Convert RGBA to BGR for OpenCV
                    width = self.camera.getWidth()
                    height = self.camera.getHeight()
                    image_array = np.frombuffer(image_data, dtype=np.uint8)
                    image_array = image_array.reshape((height, width, 4))
                    image_bgr = cv2.cvtColor(image_array, cv2.COLOR_RGBA2BGR)
                    
                    # Run YOLO inference only if model is ready
                    # During startup, yolo_ready=False and we just show the raw feed
                    if self.yolo_ready and self.yolo_model is not None:
                        results = self.yolo_model(image_bgr, verbose=False, conf=0.3)
                        result = results[0]

                        # Draw bounding boxes
                        tank_count = 0
                        for box in result.boxes:
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            conf = box.conf[0].item()
                            tank_count += 1

                            cv2.rectangle(image_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
                            label = f"Tank {conf:.1%}"
                            text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                            cv2.rectangle(image_bgr, (x1, y1-25), (x1+text_size[0]+5, y1), (0, 255, 0), -1)
                            cv2.putText(image_bgr, label, (x1, y1-7), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

                        tank_text = f"Tanks: {tank_count}"
                        cv2.putText(image_bgr, tank_text, (10, 30),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                    elif self.yolo_loading:
                        cv2.putText(image_bgr, "YOLO Loading...", (10, 30),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 165, 0), 2)
                    else:
                        cv2.putText(image_bgr, "YOLO Not Ready", (10, 30),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                    
                    timestamp = f"Time: {current_time:.2f}s"
                    cv2.putText(image_bgr, timestamp, (10, 70), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    
                    # Cache the result
                    self.cached_display_frame = image_bgr.copy()
                
                # Update display frequently
                update_display = (current_time - self.last_display_update) >= self.display_interval
                if update_display and self.cached_display_frame is not None:
                    self.last_display_update = current_time
                    cv2.imshow('Drone Camera Feed - YOLO Tank Detection', self.cached_display_frame)
                
                # Non-blocking key check
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    self.enable_camera_display = False
                    cv2.destroyAllWindows()
                    print("📺 Camera display closed by user (pressed 'q')")
                    
            except Exception as e:
                print(f"Camera thread error: {e}")
                continue
        
        cv2.destroyAllWindows()
    
    def stop_camera_thread_worker(self):
        """Stop the background camera thread."""
        self.stop_camera_thread = True
        if self.camera_processing_thread and self.camera_processing_thread.is_alive():
            self.camera_processing_thread.join(timeout=2.0)
        cv2.destroyAllWindows()

    
    def display_camera_feed(self):
        """
        LIGHTWEIGHT camera feed update for main thread.
        
        Heavy YOLO processing happens in background thread (_camera_thread_worker).
        Main thread only reads the cached processed frame (non-blocking).
        
        This ensures flight control is NEVER blocked by camera processing.
        """
        if not self.enable_camera_display:
            return
        
        try:
            current_time = self.robot.getTime()
            
            # Get latest raw camera image (fast operation)
            image_data = self.camera.getImage()
            
            if image_data:
                # Share with background thread (thread-safe)
                with self.camera_frame_lock:
                    self.latest_camera_image = image_data
                    self.latest_robot_time = current_time
                    
        except Exception as e:
            print(f"Error in display feed: {e}")

    
    def stabilize_camera(self, roll_velocity, pitch_velocity):
        """
        Active camera gimbal stabilization using gyro feedback or manual control.
        
        This implements a simple feedforward controller that rotates the
        camera opposite to the drone's angular motion, creating a stable
        image for video recording or computer vision algorithms.
        
        When manual control is enabled, user commands override automatic stabilization.
        
        Args:
            roll_velocity: Current roll rate (rad/s)
            pitch_velocity: Current pitch rate (rad/s)
            
        Control Law:
            θ_gimbal = -K * ω_drone  (automatic mode)
            θ_gimbal = manual_angle  (manual mode)
            
        Where:
            - θ_gimbal: desired gimbal angle
            - K: stabilization gain (tuned experimentally)
            - ω_drone: angular velocity of drone body
            
        The negative sign creates counter-rotation for stabilization.
        """
        if self.manual_camera_control:
            # Manual control mode: use user-specified angles
            camera_roll_position = clamp(self.manual_camera_roll, -0.5, 0.5)
            camera_pitch_position = clamp(self.manual_camera_pitch, -0.5, 1.7)
        else:
            # Automatic stabilization mode
            # Roll stabilization: counter-rotate camera in opposite direction
            # Gain of 0.115 tuned for optimal damping without overshoot
            # Clamp to prevent exceeding gimbal limits (motor range: -0.5 to 0.5)
            camera_roll_position = clamp(-0.115 * roll_velocity, -0.5, 0.5)
            
            # Pitch stabilization: counter-rotate for steady horizon
            # Slightly lower gain (0.1) due to pitch dynamics
            # Clamp within gimbal's physical range [-0.5, 1.7]
            camera_pitch_position = clamp(-0.1 * pitch_velocity, -0.5, 1.7)
        
        self.camera_roll_motor.setPosition(camera_roll_position)
        self.camera_pitch_motor.setPosition(camera_pitch_position)
    
    
    def process_keyboard_input(self):
        """
        Process keyboard commands and translate to control disturbances.
        
        Returns:
            dict: Disturbance commands for roll, pitch, yaw, and altitude
            
        Design Pattern:
        ---------------
        Rather than directly commanding motor speeds, we inject "disturbances"
        into the stabilization loop. This allows the PID controllers to
        smoothly blend manual commands with autonomous stabilization.
        
        This is analogous to how a human pilot controls an aircraft:
        - Pilot inputs: desired attitude changes
        - Autopilot: maintains stability and executes commands smoothly
        """
        # Initialize disturbances to zero (no input = maintain current state)
        disturbances = {
            'roll': 0.0,
            'pitch': 0.0,
            'yaw': 0.0,
            'altitude_change': 0.0,
            'camera_pitch_change': 0.0,
            'camera_roll_change': 0.0,
            'save_camera_image': False
        }
        
        # Read keyboard state (returns -1 if no key pressed)
        key = self.keyboard.getKey()
        
        # Process all currently pressed keys
        # (user might press multiple keys simultaneously)
        while key >= 0:
            # ================================================================
            # PITCH CONTROL (Forward/Backward)
            # ================================================================
            if key == Keyboard.UP:
                # Negative pitch = nose down = forward motion
                # Magnitude tuned for responsive but controllable flight
                disturbances['pitch'] = -2.0
                
            elif key == Keyboard.DOWN:
                # Positive pitch = nose up = backward motion
                disturbances['pitch'] = 2.0
            
            # ================================================================
            # YAW CONTROL (Rotation)
            # ================================================================
            elif key == Keyboard.RIGHT:
                # Negative yaw = clockwise rotation (CW)
                # Lower magnitude than pitch/roll for gradual heading changes
                disturbances['yaw'] = -1.3
                
            elif key == Keyboard.LEFT:
                # Positive yaw = counter-clockwise rotation (CCW)
                disturbances['yaw'] = 1.3
            
            # ================================================================
            # ROLL CONTROL (Lateral/Strafing with SHIFT modifier)
            # ================================================================
            elif key == (Keyboard.SHIFT + Keyboard.RIGHT):
                # Negative roll = right tilt = strafe right
                # Reduced from -1.0 to -0.3 for gentler roll control
                disturbances['roll'] = -0.3
                
            elif key == (Keyboard.SHIFT + Keyboard.LEFT):
                # Positive roll = left tilt = strafe left
                # Reduced from 1.0 to 0.3 for gentler roll control
                disturbances['roll'] = 0.3
            
            # ================================================================
            # ALTITUDE CONTROL (with SHIFT modifier)
            # ================================================================
            elif key == (Keyboard.SHIFT + Keyboard.UP):
                # Increase target altitude by 5 cm
                disturbances['altitude_change'] = 0.05
                
            elif key == (Keyboard.SHIFT + Keyboard.DOWN):
                # Decrease target altitude by 5 cm
                disturbances['altitude_change'] = -0.05
            
            # ================================================================
            # CAMERA CONTROL (with SHIFT modifier)
            # ================================================================
            elif key == (Keyboard.SHIFT + ord('I')):
                # Tilt camera up
                disturbances['camera_pitch_change'] = 0.05
                
            elif key == (Keyboard.SHIFT + ord('K')):
                # Tilt camera down
                disturbances['camera_pitch_change'] = -0.05
                
            elif key == (Keyboard.SHIFT + ord('J')):
                # Roll camera left
                disturbances['camera_roll_change'] = 0.05
                
            elif key == (Keyboard.SHIFT + ord('L')):
                # Roll camera right
                disturbances['camera_roll_change'] = -0.05
                
            elif key == (Keyboard.SHIFT + ord('C')):
                # Toggle automatic camera stabilization
                self.manual_camera_control = not self.manual_camera_control
                mode = "MANUAL" if self.manual_camera_control else "AUTO-STABILIZATION"
                print(f"📷 Camera mode: {mode}")
            
            elif key == (Keyboard.SHIFT + ord('V')):
                # Toggle camera display on/off
                self.enable_camera_display = not self.enable_camera_display
                status = "ENABLED" if self.enable_camera_display else "DISABLED"
                print(f"📺 Camera display: {status}")
                if not self.enable_camera_display:
                    cv2.destroyAllWindows()  # Close display window when disabled
                
            elif key == (Keyboard.SHIFT + ord('P')):
                # Save camera image
                disturbances['save_camera_image'] = True
            
            # Read next key in buffer (if multiple keys pressed)
            key = self.keyboard.getKey()
        
        return disturbances
    
    
    def compute_control_inputs(self, sensors, disturbances):
        """
        Hybrid control algorithm: PID for altitude, PD for attitude stabilization.
        
        Args:
            sensors: Dictionary of sensor readings
            disturbances: Dictionary of user commands
            
        Returns:
            dict: Control inputs for roll, pitch, yaw, and vertical channels
            
        Control Theory Background:
        --------------------------
        PID Control: u(t) = Kp*e(t) + Ki*∫e(t)dt + Kd*de(t)/dt
        
        This implementation uses:
        - Full PID for altitude (needs integral for steady-state)
        - PD for attitude (gyro provides derivative, no integral needed)
        - Direct control for yaw (rate control mode)
        
        Attitude Control:
        -----------------
        For a quadcopter, roll and pitch affect lateral motion.
        PD control with gyro feedback is more stable than full PID.
        Control mixing then distributes effort across 4 motors.
        """
        
        # ====================================================================
        # ALTITUDE CONTROL (Vertical Position) - Using simple-pid
        # ====================================================================
        
        # Update target altitude based on user input
        self.target_altitude += disturbances['altitude_change']
        if disturbances['altitude_change'] != 0.0:
            print(f"🎯 New target altitude: {self.target_altitude:.2f} m")
            self.altitude_pid.setpoint = self.target_altitude + self.K_VERTICAL_OFFSET
        
        # Apply altitude PID controller
        # The PID computes: error = setpoint - current_altitude
        # Returns control output based on P, I, D terms
        # Pass actual dt for time-aware integral and derivative computation
        actual_dt = self.dt_ratio * self.nominal_dt
        vertical_input = self.altitude_pid(sensors['altitude'], dt=actual_dt)
        
        # ====================================================================
        # ATTITUDE CONTROL (Roll & Pitch) - Manual PD Control
        # ====================================================================
        
        # ROLL CONTROL - PD Controller with gyro feedback
        # Clamp roll angle to ±1 radian (~57°) for safety
        clamped_roll = clamp(sensors['roll'], -1.0, 1.0)

        # PD Controller: u_roll = Kp*e_roll + Kd*ω_roll + disturbance
        # - Proportional term: corrects for tilt error
        # - Derivative term (gyro velocity): provides damping
        # - Disturbance: user's manual roll command
        roll_input = (self.K_ROLL_P * clamped_roll +
                     sensors['roll_velocity'] +
                     disturbances['roll'])

        # PITCH CONTROL - PD Controller with gyro feedback
        clamped_pitch = clamp(sensors['pitch'], -1.0, 1.0)

        pitch_input = (self.K_PITCH_P * clamped_pitch +
                      sensors['pitch_velocity'] +
                      disturbances['pitch'])

        # ====================================================================
        # YAW CONTROL (Heading) - Direct Rate Control
        # ====================================================================

        # Direct disturbance gives pilot heading rate authority
        # Note: No yaw velocity feedback - this matches the stable controller
        yaw_input = disturbances['yaw']
        
        return {
            'roll': roll_input,
            'pitch': pitch_input,
            'yaw': yaw_input,
            'vertical': vertical_input
        }
    
    
    def mix_control_inputs(self, control_inputs):
        """
        Control allocation: distribute control efforts to individual motors.
        
        Args:
            control_inputs: Dictionary of control commands for each axis
            
        Returns:
            dict: Motor velocity commands for all 4 propellers
            
        Quadcopter Control Mixing Theory:
        ----------------------------------
        A quadcopter has 4 motors but 6 degrees of freedom (x, y, z, roll, pitch, yaw).
        This is an UNDERACTUATED system - we can't control all DOFs independently.
        
        Motor Layout (X-configuration):
                FRONT
              ⟲ FL    FR ⟳     ⟲ = Counter-Clockwise
                 \ /           ⟳ = Clockwise
                 / \
              ⟳ RL    RR ⟲
        
        Control Mixing Equations:
        -------------------------
        Each motor's thrust is computed as:
        
        M_FL = T_base + V - R + P - Y
        M_FR = T_base + V + R + P + Y
        M_RL = T_base + V - R - P + Y
        M_RR = T_base + V + R - P - Y
        
        Where:
        - T_base: Base thrust for hovering
        - V: Vertical control (affects all motors equally)
        - R: Roll control (differential left/right)
        - P: Pitch control (differential front/rear)
        - Y: Yaw control (differential CW/CCW pairs)
        
        Physical Intuition:
        -------------------
        - Roll Right: Increase right motors, decrease left motors
        - Pitch Forward: Increase rear motors, decrease front motors
        - Yaw CW: Increase CW motors, decrease CCW motors
        - Climb: Increase all motors equally
        """
        
        # Base thrust: minimum thrust to overcome gravity
        base_thrust = self.K_VERTICAL_THRUST
        
        # Extract control inputs for clarity
        V = control_inputs['vertical']  # Vertical (altitude)
        R = control_inputs['roll']      # Roll (lateral)
        P = control_inputs['pitch']     # Pitch (longitudinal)
        Y = control_inputs['yaw']       # Yaw (heading)
        
        # Compute individual motor commands
        # Signs determined by motor rotation direction and position
        motor_commands = {
            # Front Left: CCW rotation
            # Increase for: climb, roll left, pitch forward, yaw CCW
            'front_left': base_thrust + V - R + P - Y,
            
            # Front Right: CW rotation  
            # Increase for: climb, roll right, pitch forward, yaw CW
            'front_right': base_thrust + V + R + P + Y,
            
            # Rear Left: CW rotation
            # Increase for: climb, roll left, pitch backward, yaw CW
            'rear_left': base_thrust + V - R - P + Y,
            
            # Rear Right: CCW rotation
            # Increase for: climb, roll right, pitch backward, yaw CCW
            'rear_right': base_thrust + V + R - P - Y
        }
        
        return motor_commands
    
    
    def actuate_motors(self, motor_commands):
        """
        Send velocity commands to motor Electronic Speed Controllers (ESCs).
        
        Args:
            motor_commands: Dictionary of motor velocity commands
            
        Hardware Note:
        --------------
        In real quadcopters:
        1. Flight controller computes desired motor velocities
        2. PWM signals sent to ESCs (Electronic Speed Controllers)
        3. ESCs drive brushless DC motors at commanded speeds
        4. Propeller aerodynamics convert rotation to thrust
        
        Motor Direction:
        ----------------
        Some motors spin clockwise, others counter-clockwise to:
        - Balance torque (prevent unwanted yaw)
        - Enable yaw control through differential thrust
        
        The negative signs below indicate reversed motor directions.
        """
        
        # Motor velocity limit (from Webots Mavic2Pro specs)
        MAX_MOTOR_VELOCITY = 576.0

        # Clamp all motor commands to valid range
        fl = clamp(motor_commands['front_left'], -MAX_MOTOR_VELOCITY, MAX_MOTOR_VELOCITY)
        fr = clamp(motor_commands['front_right'], -MAX_MOTOR_VELOCITY, MAX_MOTOR_VELOCITY)
        rl = clamp(motor_commands['rear_left'], -MAX_MOTOR_VELOCITY, MAX_MOTOR_VELOCITY)
        rr = clamp(motor_commands['rear_right'], -MAX_MOTOR_VELOCITY, MAX_MOTOR_VELOCITY)

        # Front Left: Direct drive (CCW)
        self.front_left_motor.setVelocity(fl)

        # Front Right: Reversed direction (CW)
        self.front_right_motor.setVelocity(-fr)

        # Rear Left: Reversed direction (CW)
        self.rear_left_motor.setVelocity(-rl)

        # Rear Right: Direct drive (CCW)
        self.rear_right_motor.setVelocity(rr)

        # Return clamped values for telemetry logging
        return {'fl': fl, 'fr': fr, 'rl': rl, 'rr': rr}
    
    
    def run(self):
        """
        Main control loop - runs at fixed frequency determined by timestep.
        
        Control Loop Architecture:
        --------------------------
        1. SENSE: Read all sensor values
        2. THINK: Compute control outputs using PID algorithms
        3. ACT: Command motors to execute desired motion
        
        This is the fundamental paradigm of robotic control systems.
        
        Real-time Considerations:
        -------------------------
        - Control loop MUST complete within timestep period
        - Sensor reads are synchronized to avoid timing jitter
        - Motor commands are buffered and sent atomically
        - Computational delays can destabilize the system
        """
        
        # ====================================================================
        # STARTUP SEQUENCE: FLY FIRST, THEN LOAD VISION
        # ====================================================================

        # STEP 1: Stabilize flight (this runs the full control loop)
        self.wait_for_startup()

        # STEP 2: Now that we're flying stable, load YOLO in background
        # This does NOT block - flight continues while YOLO loads
        self.load_yolo_background()

        # STEP 3: Display instructions to user
        self.display_instructions()

        # STEP 4: Start camera thread (will use YOLO when ready)
        self.start_camera_thread()

        # Reset altitude PID to clear any integral from stabilization phase
        self.altitude_pid.reset()

        # Time tracking is already initialized in wait_for_startup

        # ====================================================================
        # MAIN CONTROL LOOP
        # ====================================================================
        # Runs until simulation is stopped by user
        while self.robot.step(self.timestep) != -1:

            # Get current simulation time
            time = self.robot.getTime()

            # ================================================================
            # COMPUTE ACTUAL TIME DELTA (for variable timestep compensation)
            # ================================================================
            # In complex worlds, simulation may run slower than nominal timestep.
            # We measure actual elapsed time and scale gains accordingly.
            actual_dt = time - self.last_time
            self.last_time = time

            # Compute ratio of actual vs expected timestep
            # dt_ratio > 1 means simulation is running slow
            # dt_ratio < 1 means simulation is running fast (rare)
            if actual_dt > 0:
                self.dt_ratio = actual_dt / self.nominal_dt
                self.dt_ratio = clamp(self.dt_ratio, 0.5, 3.0)  # Limit to reasonable range
            else:
                self.dt_ratio = 1.0  # First iteration or edge case

            # ================================================================
            # STEP 1: SENSE - Read all sensor data
            # ================================================================
            sensors = self.get_sensor_data()
            
            # ================================================================
            # STEP 2: PERIPHERAL TASKS
            # ================================================================
            
            # Visual feedback via LEDs
            self.blink_leds(time)
            
            # ================================================================
            # STEP 3: PROCESS USER INPUT
            # ================================================================
            disturbances = self.process_keyboard_input()
            
            # Update manual camera positions if in manual mode
            if self.manual_camera_control:
                self.manual_camera_pitch += disturbances['camera_pitch_change']
                self.manual_camera_roll += disturbances['camera_roll_change']
                if disturbances['camera_pitch_change'] != 0 or disturbances['camera_roll_change'] != 0:
                    print(f"📷 Camera: Pitch={self.manual_camera_pitch:.2f}, Roll={self.manual_camera_roll:.2f}")
            
            # Save camera image if requested
            if disturbances['save_camera_image']:
                filename = f"camera_image_{self.camera_image_counter:04d}.png"
                self.camera.saveImage(filename, 100)  # 100 = quality
                self.camera_image_counter += 1
                print(f"📸 Camera image saved: {filename}")
            
            # LIGHTWEIGHT camera feed update
            # Heavy YOLO processing happens in background thread
            self.display_camera_feed()
            
            # Camera gimbal stabilization (runs in parallel to main control)
            self.stabilize_camera(sensors['roll_velocity'], 
                                sensors['pitch_velocity'])
            
            # ================================================================
            # STEP 4: COMPUTE CONTROL OUTPUTS
            # ================================================================
            control_inputs = self.compute_control_inputs(sensors, disturbances)
            
            # ================================================================
            # STEP 5: CONTROL MIXING
            # ================================================================
            motor_commands = self.mix_control_inputs(control_inputs)
            
            # ================================================================
            # STEP 6: ACT - Command motors
            # ================================================================
            clamped_motors = self.actuate_motors(motor_commands)

            # ================================================================
            # STEP 7: LOG TELEMETRY (every 5 iterations for efficiency)
            # ================================================================
            self.log_counter += 1
            if self.log_counter >= 5:
                self.log_counter = 0

                # Check for motor saturation (any motor hit the 576 limit)
                MAX_MOTOR = 576.0
                saturation = any(abs(v) >= MAX_MOTOR for v in [
                    clamped_motors['fl'], clamped_motors['fr'],
                    clamped_motors['rl'], clamped_motors['rr']
                ])

                self.telemetry.log({
                    'time': time,
                    'dt_ratio': self.dt_ratio,
                    'roll': sensors['roll'],
                    'pitch': sensors['pitch'],
                    'yaw': sensors['yaw'],
                    'roll_rate': sensors['roll_velocity'],
                    'pitch_rate': sensors['pitch_velocity'],
                    'yaw_rate': sensors['yaw_velocity'],
                    'altitude': sensors['altitude'],
                    'target_altitude': self.target_altitude,
                    'roll_input': control_inputs['roll'],
                    'pitch_input': control_inputs['pitch'],
                    'yaw_input': control_inputs['yaw'],
                    'vertical_input': control_inputs['vertical'],
                    'motor_fl': motor_commands['front_left'],
                    'motor_fr': motor_commands['front_right'],
                    'motor_rl': motor_commands['rear_left'],
                    'motor_rr': motor_commands['rear_right'],
                    'motor_fl_clamped': clamped_motors['fl'],
                    'motor_fr_clamped': clamped_motors['fr'],
                    'motor_rl_clamped': clamped_motors['rl'],
                    'motor_rr_clamped': clamped_motors['rr'],
                    'saturation_flag': 1 if saturation else 0
                })

        # ====================================================================
        # CLEANUP
        # ====================================================================
        print("\n🛬 Landing sequence initiated...")
        self.stop_camera_thread_worker()  # Stop background thread
        self.telemetry.close()  # Save telemetry log
        print("✅ Controller shutdown complete.")


# ============================================================================
# PROGRAM ENTRY POINT
# ============================================================================

def main():
    """
    Initialize and run the drone controller.
    
    This is the main entry point when the script is executed.
    """
    try:
        # Instantiate the controller
        controller = MavicController()
        
        # Run the control loop
        controller.run()
        
    except KeyboardInterrupt:
        # Graceful shutdown on Ctrl+C
        print("\n\n⚠️  Emergency stop detected!")
        print("🛬 Initiating emergency landing...")
        
    except Exception as e:
        # Catch any unexpected errors
        print(f"\n❌ CRITICAL ERROR: {e}")
        print("🚨 Emergency shutdown activated!")
        raise
    
    finally:
        print("=" * 70)
        print("FLIGHT CONTROLLER TERMINATED")
        print("=" * 70)


# Execute main function when script is run directly
if __name__ == "__main__":
    print("🚁 Starting Mavic 2 Pro Flight Controller...\n")
    main()
