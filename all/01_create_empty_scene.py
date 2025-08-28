import pr2
from pr2.envs import Env

"""
This tutorial demonstrates how to create and
run a basic default simulation environment using
the PR2 (Robot) framework.
"""


def main():
    env = Env()  # load from default env config file
    env.reset()
    while pr2.app.is_running:
        # If simulation is stopped, then exit.
        # Important: Please do not remove this line.
        if env.is_stopped:
            break
        env.step()


if __name__ == "__main__":
    main()
    # close pr2
    pr2.app.close()
