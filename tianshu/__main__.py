"""Command line interface for the Tianshu research archive."""

import argparse
import os

from tianshu.runner import case_index, reproduce, run_one


def main():
    parser = argparse.ArgumentParser(prog="python -m tianshu")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser(
        "verify", help="check all reference results using only the standard library"
    )
    sub.add_parser("list", help="print the supported case names")
    run = sub.add_parser("run", help="simulate and audit one named case")
    run.add_argument(
        "--case", default="cuspautoN0", help="see the list command for valid names"
    )
    replay = sub.add_parser(
        "reproduce", help="rerun and audit one complete experimental suite"
    )
    replay.add_argument("--version", type=int, choices=(12, 13), default=13)
    replay.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.cmd == "list":
        for name, (version, _) in case_index().items():
            print(f"U{version}  {name}")
        return 0
    if args.cmd == "verify":
        from tianshu.verify import verify

        verify()
        return 0
    if not __debug__:
        parser.error(
            "Run without -O or -OO to keep all physics audit assertions enabled."
        )
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    if args.cmd == "run":
        if args.case not in case_index():
            parser.error(
                "Unknown case. Run 'python -m tianshu list' for the case names."
            )
        return 0 if run_one(args.case) else 1
    if args.workers < 1:
        parser.error("--workers must be positive")
    return 0 if reproduce(args.version, args.workers) else 1


if __name__ == "__main__":
    raise SystemExit(main())
