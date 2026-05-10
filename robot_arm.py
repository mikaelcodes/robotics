import pybullet as p
import pybullet_data
import time

# Connect to PyBullet in GUI mode
p.connect(p.GUI)

# Set the search path to find URDF files (includes PyBullet's default URDFs)
p.setAdditionalSearchPath(pybullet_data.getDataPath())

# Load the plane URDF (ground)
p.loadURDF("plane.urdf")

# Load the default KUKA robotic arm URDF from PyBullet's data directory
robot_id = p.loadURDF("kuka_iiwa/model.urdf", basePosition=[0, 0, 0.5])

# Set gravity for the simulation
p.setGravity(0, 0, -9.81)

# Run the simulation for a while (2000 steps)
for i in range(2000):
    p.stepSimulation()
    time.sleep(1/240)  # Step the simulation at 240Hz
