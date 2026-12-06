from pathlib import Path
import pybullet as p
import pybullet_data
import time

# Connect to PyBullet GUI visualizer
physicsClient = p.connect(p.GUI)
p.setAdditionalSearchPath(pybullet_data.getDataPath()) 
p.setGravity(0, 0, -9.81)
# p.loadURDF("plane.xml")

# Load robot URDF relative to this script directory (cross-platform)
robot_path = str(Path(__file__).resolve().parent / "VLA_Bot_FOR_URDF_V2.urdf")
robotId = p.loadURDF(robot_path, useFixedBase=True)

# Create debug sliders for each movable joint
num_joints = p.getNumJoints(robotId)
params = []
for i in range(num_joints):
    info = p.getJointInfo(robotId, i)
    if info[2] != p.JOINT_FIXED:
        name = info[1].decode("utf-8")
        params.append((i, p.addUserDebugParameter(name, -3.14, 3.14, 0)))

while True:
    for joint_index, param_id in params:
        target_pos = p.readUserDebugParameter(param_id)
        p.setJointMotorControl2(robotId, joint_index, p.POSITION_CONTROL, target_pos)
    p.stepSimulation()
    time.sleep(1./240.)
