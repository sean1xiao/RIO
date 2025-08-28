import pr2
from pr2.pathcfg import DataPath
from pr2.utils import urdf_import

""""
This script demonstrates how to convert a URDF file of the
Aelos biped model to USD format.

Note:
1. PR2 requires the robot model in USD format. Ensure you have
   Aelos in USD format before starting other tutorials.
2. Differences between `biped_Aelos` and `biped_Aelos_rl`:
   In the URDF file of `biped_Aelos_rl`, all joints except those
   in the legs are fixed joint types. This file is used for
   reinforcement learning (RL) gait training.
"""


def main():
    # Paths to the URDF files
    urdf_paths = [
        f"{DataPath.agent_urdf}/biped_Aelos/urdf/biped_Aelos.urdf",
        f"{DataPath.agent_urdf}/biped_Aelos_rl/urdf/biped_Aelos_rl.urdf",
    ]

    for urdf in urdf_paths:
        success, usd_path = urdf_import(urdf)
        if success:
            print("[INFO]: URDF successfully converted to USD:")
            print(f"       USD File Path: {usd_path}")
        else:
            print(f"[ERROR]: Conversion failed for URDF file: {urdf}")


if __name__ == "__main__":
    try:
        main()
    finally:
        pr2.app.close()
