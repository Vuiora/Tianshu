"""Recorded link evidence, optional USB bench acquisition and offline replay."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from tianshu.paths import INPUTS


@dataclass(frozen=True)
class LinkProfile:
    name: str
    packets: int
    matched: int
    median_rtt_ms: float
    p95_rtt_ms: float
    max_rtt_ms: float
    round_p95_rtt_ms: tuple[float, ...]
    flight_controller_bridge: bool = False

    @property
    def success_rate(self):
        return self.matched / self.packets

    @property
    def loss_rate(self):
        return 1 - self.matched / self.packets

    def meets_rtt_budget(self, budget_ms=15):
        return self.matched == self.packets and self.p95_rtt_ms <= budget_ms

    def safe_for_flight_control(self):
        return self.flight_controller_bridge


def load_profiles(path: Path | None = None) -> dict[str, LinkProfile]:
    source = path or INPUTS / "link_profiles.json"
    doc = json.loads(source.read_text(encoding="utf-8"))
    if (
        not isinstance(doc, dict)
        or doc.get("schema") != 1
        or not isinstance(doc.get("profiles"), dict)
    ):
        raise ValueError("invalid link profile schema")
    result = {}
    for name, raw in doc["profiles"].items():
        if raw["flight_controller_bridge"] is not False:
            raise ValueError("bench profiles cannot enable flight control")
        n, matched = raw["packets"], raw["matched"]
        if (
            type(n) is not int
            or type(matched) is not int
            or n <= 0
            or not 0 <= matched <= n
        ):
            raise ValueError("invalid packet counts")
        if (
            not math.isclose(raw["success_rate"], matched / n, abs_tol=1e-6)
            or not 0 <= raw["within_15ms"] <= matched / n
        ):
            raise ValueError("inconsistent reply rates")
        times = [raw[k] for k in ("median_rtt_ms", "p95_rtt_ms", "max_rtt_ms")]
        rounds = tuple(raw.get("round_p95_rtt_ms", ()))
        if (
            not all(math.isfinite(x) and x > 0 for x in (*times, *rounds))
            or times != sorted(times)
            or any(r > times[-1] for r in rounds)
        ):
            raise ValueError("invalid RTT summary")
        if name == "ws63_wifi" and (n != 300 or len(rounds) != 3):
            raise ValueError("expected three rounds of 100")
        result[name] = LinkProfile(
            name, n, matched, *times, rounds, bool(raw["flight_controller_bridge"])
        )
    return result


def capture_report(folder, budget_ms=15, with_replay=False):
    from tianshu.ws63 import check_capture, summarize

    samples, durations = check_capture(
        (folder / "COM7.log").read_bytes(), (folder / "COM15.log").read_bytes()
    )
    summary = summarize(samples, durations)
    if with_replay:
        from tianshu.link_replay import replay

        summary["offline_exchange"] = replay(samples)
    return dict(
        source=folder.name,
        scope="WS63 USB bench only",
        flight_controller_bridge=False,
        budget_ms=budget_ms,
        pooled_pass=summary["p95_rtt_ms"] <= budget_ms,
        each_round_pass=[r <= budget_ms for r in summary["round_p95_rtt_ms"]],
        **summary,
    )


def run_check(args):
    live = args.cmd == "ws63-listen"
    budget = 15.0 if live else args.budget_ms
    if not math.isfinite(budget) or budget <= 0:
        raise ValueError("invalid RTT budget")
    if live:
        from tianshu.ws63 import listen

        folder = listen(args.timeout_s)
        print(f"USB 台架记录 · {folder}")
    elif args.capture:
        folder = Path(args.capture)
    else:
        if args.replay:
            raise ValueError("回放需要 --capture 提供双端逐包记录")
        p = load_profiles()[args.profile]
        passed = p.meets_rtt_budget(budget)
        print(
            f"历史台架 · {p.name} · {p.matched}/{p.packets} · 中位 {p.median_rtt_ms:g} ms · "
            f"P95 {p.p95_rtt_ms:g} ms · 最大 {p.max_rtt_ms:g} ms · "
            f"合并 {'PASS' if passed else 'BLOCK'} · 飞控未连接"
        )
        for i, ms in enumerate(p.round_p95_rtt_ms, 1):
            print(f"第 {i} 轮 P95 {ms:g} ms · {'PASS' if ms <= budget else 'BLOCK'}")
        return 0 if passed else 2
    summary = capture_report(folder, budget, args.replay)
    output = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
    if live:
        (folder / "summary.json").write_text(output + "\n", encoding="utf-8")
    print(output)
    return 0 if summary["pooled_pass"] else 2
