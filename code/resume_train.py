"""Resume an interrupted Ultralytics training from its last.pt checkpoint.

Usage: python code/resume_train.py <path/to/last.pt> [fmix_prob]
"""

import sys


def main():
    ckpt = sys.argv[1]
    if len(sys.argv) > 2 and float(sys.argv[2]) > 0:
        import fmix

        fmix.PROB = float(sys.argv[2])
        fmix.register()

    from ultralytics import YOLO

    model = YOLO(ckpt)
    model.train(resume=True)


if __name__ == "__main__":
    main()
