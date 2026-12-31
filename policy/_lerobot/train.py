"""lerobot-train with PyAV video decoding; all arguments are passed on."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

if __name__ == "__main__":
    from lerobot.scripts.lerobot_train import main
    from _lerobot.video import patch
    patch(); main()                                                              # workers are forked and keep the patch
