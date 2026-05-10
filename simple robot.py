import pybullet as p
import pybullet_data
import time

# Connect to PyBullet
physicsClient = p.connect(p.GUI)

# Setup environment
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.8)

# Load plane and rocket
plane_id = p.loadURDF("plane.urdf")
rocket_id = p.loadURDF("r2d2.urdf", [0, 0, 1])
rocket_id2 = p.loadURDF("r2d2.urdf", [1, 0, 1])

# Simulate thrust
for step in range(30000):
    p.stepSimulation()
    p.setJointMotorControlArray(
        rocket_id,
        jointIndices=[0,1,2, 3],  # Assuming these are the wheel joints
        controlMode=p.VELOCITY_CONTROL,
        targetVelocities=[20, 20, 20, 20]  # Turn by making one wheel slower
    ) #move robot
    p.setJointMotorControlArray(
        rocket_id2,
        jointIndices=[0,1,2, 3],
        controlMode=p.VELOCITY_CONTROL,
        targetVelocities=[-20, -20, -20, -20] )


    time.sleep(1/2400)

p.disconnect()

