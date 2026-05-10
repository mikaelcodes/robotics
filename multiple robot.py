import pybullet as p
import pybullet_data
import random

# Connect to PyBullet
p.connect(p.GUI)

# Set up search path for URDF files
p.setAdditionalSearchPath(pybullet_data.getDataPath())

# Load URDF models
urdf_files = [
    "r2d2.urdf",  # R2D2 - Star Wars-inspired robot model
    "kuka_iiwa/model.urdf",  # KUKA LBR iiwa - Industrial robotic arm
    "franka_panda/panda.urdf",  # Franka Emika Panda - 7-DOF robotic manipulator
    "husky/husky.urdf",  # Husky UGV - Unmanned Ground Vehicle
    "pr2_gripper.urdf",  # Willow Garage PR2 - Personal robot
    "sphere2.urdf"  # Sphere - Basic shape for collision testing
]

robot_ids = []
ppp = -4
for urdf_file in urdf_files:
    x = ppp  # Random x position
    y = random.uniform(-2, 2)  # Random y position
    z = random.uniform(0, 1)   # Random z position (usually close to ground)
    robot_id = p.loadURDF(urdf_file, basePosition=[x, y, z], useFixedBase=False)
    robot_ids.append(robot_id)
    ppp += 2

# Set gravity for simulation
p.setGravity(0, 0,0)

# Apply joint motor control for walking
for robot_id in robot_ids:
    num_joints = p.getNumJoints(robot_id)
    
    # Apply walking control to each joint, assuming some joints can simulate legs
    for joint_index in range(num_joints):
        p.setJointMotorControl2(
            bodyIndex=robot_id,
            jointIndex=joint_index,
            controlMode=p.POSITION_CONTROL,
            targetPosition=random.uniform(-0.5, 0.5),  # Random target position for walking motion
            force=500  # Maximum force applied
        )

# Keep the simulation running
p.setRealTimeSimulation(1)
input("Press Enter to exit...")  # Keeps the GUI open
p.disconnect()
