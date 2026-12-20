"""Select a backend. Each backend runs in its own Python environment."""

import argparse
import sys


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__, add_help=False, allow_abbrev=False)
    parser.add_argument("--backend", choices=("supermimic", "ppo"), required=True)
    if argv in (["--help"], ["-h"]):
        parser.print_help()
        return
    args, rest = parser.parse_known_args(argv)
    if args.backend == "ppo":
        from .m6_train import main as run
    else:
        from .world import main as run
    run(rest)


if __name__ == "__main__":
    main()
