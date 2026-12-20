"""Run both trackers from reference generation through evaluation and optional video."""

import argparse
import subprocess
import sys

from .catalog import ROOT
from .gait import PROFILES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trainer", required=True, help="Python in the upstream training environment"
    )
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--skills", action="store_true")
    parser.add_argument("--robot", choices=PROFILES)
    args = parser.parse_args()
    if args.robot and args.video:
        parser.error("The paired video requires both public profiles; omit --robot")
    mode = ["--skills"] if args.skills else []
    if args.robot:
        mode.extend(["--robot", args.robot])
    fetch = ["--fetch"] if args.fetch else []
    stages = [
        (sys.executable, "gait", fetch),
        (args.trainer, "imitate", []),
        (sys.executable, "gait_eval", []),
    ]
    if args.video:
        stages.append((sys.executable, "film", fetch))
    for python, module, flags in stages:
        subprocess.run([python, "-m", "quadmimic." + module, *flags, *mode], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
