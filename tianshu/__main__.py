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
    u14 = sub.add_parser("u14", help="simulate and audit the offline transfer candidate")
    u14.add_argument("--workers", type=int, default=1)
    u14.add_argument("--audit-only", action="store_true")
    u14.add_argument("--group", action="append", choices=[p+k for p in ("","b") for k in
        ("cusp","limits13","angles13","midpoint","late")])
    lift = sub.add_parser("liftoff", help="run the offline captive liftoff/landing exercise")
    lift.add_argument("--scenario", choices=["all","nominal","disturbance","dropout","single_loss"], default="all")
    lift.add_argument("--json", action="store_true")
    lift.add_argument("--light", action="store_true", help="use U14c 150 g ballast in a separate run")
    lift.add_argument("--wide", action="store_true", help="use the experimental 130 mm cradle channel")
    lift.add_argument("--audit-only", action="store_true", help="replay and audit existing motion logs")
    lift.add_argument("--workers", type=int, default=1)
    preflight = sub.add_parser(
        "preflight", help="read-only gate for the next physical test stage"
    )
    preflight.add_argument("--json", action="store_true")
    preflight.add_argument("--evidence", help="local physical evidence CSV")
    link = sub.add_parser(
        "link-check", help="check a recorded transport profile without opening hardware"
    )
    source = link.add_mutually_exclusive_group()
    source.add_argument("--profile", default="ws63_wifi")
    source.add_argument("--capture", help="directory with COM7.log and COM15.log")
    link.add_argument("--budget-ms", type=float, default=15.0)
    link.add_argument("--replay", action="store_true", help="offline Exchange replay from capture")
    ws63 = sub.add_parser(
        "ws63-listen", help="collect a complete two-board WS63 bench run"
    )
    ws63.add_argument("--timeout-s", type=int, default=120)
    ws63.add_argument("--replay", action="store_true", help="offline Exchange replay after capture")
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
    if args.cmd == "preflight":
        from tianshu.readiness import main as readiness_main

        options = ["--json"] if args.json else []
        if args.evidence:
            options.append("--evidence=" + args.evidence)
        return readiness_main(options)
    if args.cmd in ("link-check", "ws63-listen"):
        from tianshu.link import run_check

        try:
            return run_check(args)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            print(f"BLOCK · 通信检查未通过 · {exc}")
            return 2
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.cmd == "u14":
        from tianshu.u14 import run_suite

        return 0 if run_suite(args.workers, args.group, args.audit_only) else 1
    if args.cmd == "liftoff":
        from tianshu.sortie import execute

        return 0 if execute(args.scenario,args.workers,args.json,args.light,args.wide,args.audit_only) else 1
    return 0 if reproduce(args.version, args.workers) else 1


if __name__ == "__main__":
    raise SystemExit(main())
