import pybullet as p
import pybullet_data

import time





p.connect(p.GUI)


# Setup environment
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -5)

plane_id = p.loadURDF("plane.urdf")

box_id = p.loadURDF("obg.urdf", [0, 0, 1])
cylinder_id = p.loadURDF("obg2.urdf", [1, 0, 1])



for _ in range(100000):
    p.stepSimulation()
    time.sleep(1/240)
