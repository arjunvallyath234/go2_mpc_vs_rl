"""Same as mjlab's `train` command, but with the Go2 task registered.
Usage: python train_go2.py Mjlab-Velocity-Flat-Unitree-Go2 [the usual train options]
"""
import go2_task  # noqa: F401  (registers Mjlab-Velocity-Flat-Unitree-Go2)
from mjlab.scripts.train import main

if __name__ == "__main__":
    main()
