"""Read-only screening of the U13 reference, U14c candidate and local evidence.

A successful screen can only request independent review. This program
cannot release parts, grant a flight clearance or communicate with aircraft.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from tianshu.candidate import verify_candidate
from tianshu.evidence import CAP, SPEC, G, measured_balance, number, read_sheet
from tianshu.paths import ROOT, RUNS
from tianshu.runner import read_card, suites
from tianshu.verify import table, verify_suite

DATA_ERRORS = (
    OSError,
    ValueError,
    KeyError,
    IndexError,
    TypeError,
    AttributeError,
    ArithmeticError,
    csv.Error,
)


@dataclass(frozen=True)
class Check:
    key: str
    label: str
    passed: bool
    value: str
    limit: str
    evidence: str


@dataclass(frozen=True)
class Readiness:
    stage: str
    status: str
    checks: tuple[Check, ...]
    static_screen: tuple[dict, ...]
    evidence_errors: tuple[str, ...]
    candidate_screen: tuple[dict, ...]
    weight_budget: dict

    def as_dict(self) -> dict:
        return asdict(self)


def mass_ledger(path):
    data = table(path)
    items = {r["item"]: number(r["total_g"]) / 1000 for r in data}
    if (
        len(data) != 20
        or len(items) != len(data)
        or not all(items)
        or min(items.values()) <= 0
        or any(int(r["count"]) <= 0 for r in data)
    ):
        raise ValueError("质量账条数、唯一性或质量异常")
    for name in ("机身含电池", "机端含主绳", "机端关节附加预留"):
        if next((r["count"] for r in data if r["item"] == name), None) != "6":
            raise ValueError("机端数量应为 6")
    if items["工件"] != 0.250:
        raise ValueError("工件不符")
    return items


def balance(items, extra_kg=0.0):
    """Ideal vertical resultant only. A failed vehicle stays suspended."""
    unit = sum(items[k] for k in ("机身含电池", "机端含主绳", "机端关节附加预留")) / 6
    gross = number(sum(items.values()) + extra_kg)
    gas = items["主囊皮和附件"] + items["氦"]
    net_n = (1.184 * 2.5**3 * 0.90 - gas) * G
    for installed, operating in ((3, 3), (6, 6), (6, 5)):
        kg = gross - (6 - installed) * unit
        required = number((kg - gas) * G - net_n)
        yield dict(
            installed=installed,
            operating=operating,
            mass_kg=kg,
            net_lift_N=net_n,
            required_N=required,
            full_surplus_N=operating * CAP - required,
            reserved_surplus_N=0.9 * operating * CAP - required,
            required_per_aircraft_with_reserve_N=required / (0.9 * operating),
        )


def _archive(root, kg):
    folder = root / "results" / "u13"
    counts = verify_suite(13, folder, kg)
    card = read_card(folder, 13)
    groups = suites(13)
    if len(card) != 84 or any(
        counts[k][1] != len(group) for k, group in groups.items()
    ):
        raise ValueError("工况表缺行")
    # Require one finite reading for each of the 24 rotor channels per case,
    # including non-maximal channels which do not influence the peak check.
    for r in table(folder / "rotors13.csv"):
        for p in ("C", "T"):
            for j in range(1, 5):
                if number(r[p + str(j)]) < 0:
                    raise ValueError("桨力峰值有误")
    for r in card.values():
        for k in (
            "kg",
            "cmd_reserve_pct",
            "actual_reserve_pct",
            "slip_mm",
            "joint_ratio",
            "gap",
            "clash",
            "min_vertical_N",
        ):
            # Failed or aborted trials may not have a post-task field.  The
            # suite verifier already checks every field that is defined for
            # that trial, so empty optional fields are retained as evidence.
            if k in ("gap", "clash") and r[k] == "" and r["status"] != "finished":
                continue
            number(r[k])

    def count(tag):
        return "%d/%d" % counts[tag]

    axial = [card[s["name"]] for s in groups["cusp"]]
    cmd, resp = [
        min(number(r[k]) for r in axial)
        for k in ("cmd_reserve_pct", "actual_reserve_pct")
    ]
    checks = [
        Check(
            "archive",
            "U13 逐例与逐桨交叉核对",
            True,
            f"{len(card)}/84 · 其中对照 48 例",
            "84 条一致",
            "results/u13",
        ),
        Check(
            "axial",
            "正反向 3 N 尖点组",
            counts["cusp"] == (16, 16),
            count("cusp"),
            "16/16",
            "scorecard13.csv",
        ),
        Check(
            "off_axis",
            "非轴向 3 N 尖点组",
            counts["angles13"] == (10, 10),
            count("angles13"),
            "10/10",
            "scorecard13.csv",
        ),
        Check(
            "limits",
            "时延、报价与步长边界",
            counts["limits13"] == (10, 10),
            count("limits13"),
            "10/10",
            "scorecard13.csv",
        ),
        Check(
            "reserve",
            "轴向最小单桨指令 / 响应余量",
            min(cmd, resp) >= 10,
            f"{cmd:.4f}% / {resp:.4f}%",
            "均 ≥10%",
            "rotors13.csv",
        ),
    ]
    eyes = json.loads((folder / "eyes13.json").read_text(encoding="utf-8-sig"))

    def bounds(key):
        lo, hi = map(number, eyes[key])
        if lo > hi:
            raise ValueError(f"{key} 范围倒置")
        return lo, hi

    lo, hi = bounds("pitch_deg")
    start, end = bounds("stroke_mm")
    weakest, _ = bounds("branch_min_N")
    if eyes["states"] <= 0 or not isinstance(eyes["bad_cases"], list):
        raise ValueError("连接座记录不完整")
    ok = (
        68 <= lo <= hi <= 112
        and 0 < start <= end < 10.5
        and weakest > 0
        and eyes["new_fail"] == 0
        and not eyes["bad_cases"]
        and not eyes.get("slack_samples")
    )
    checks.append(
        Check(
            "connection_angle",
            "连接座与四支公差复核",
            ok,
            f"{lo:.3f}°–{hi:.3f}° · {eyes['new_fail']} 组超限",
            "68°–112°、行程 <10.5 mm、无松支、全部收敛合格",
            "eyes13.json",
        )
    )
    return checks


def _physical(sheet):
    checks = []

    def add(key, label, ok, value, limit):
        checks.append(Check(key, label, bool(ok), value, limit, sheet.source))

    def count(key):
        n = len(sheet.group(key))
        total = sum(c == key for c, _ in SPEC)
        return n == total, f"{n}/{total}"

    add(
        "records",
        "实物记录索引",
        bool(sheet.entries) and not sheet.errors,
        f"{len(sheet.entries)} 条已复核，{len(sheet.errors)} 条异常",
        "本地附件可查，录入和复核分开",
    )
    for key, cat, label, limit in [
        (
            "measured_mass",
            "aircraft_mass",
            "逐机带电池称重",
            "现有 3 架先填，六机需 6 条",
        ),
        ("interfaces", "interface_mass", "机端与主绳称重", "每架 1 条"),
        (
            "structure",
            "structure_bench",
            "首样、承力路径与独立保护",
            "逐座与整机台架记录",
        ),
        (
            "flight_controller",
            "flight_safety",
            "飞控、安全回路和独立复核",
            "含失链、室内定位、急停与硬件在环",
        ),
    ]:
        complete, value = count(cat)
        add(key, label, complete, value, limit)
    net = sheet.group("balloon_net_lift").get("main")
    add(
        "net_lift",
        "主囊实测净提力下界",
        net is not None,
        f"{net:.3f} N" if net else "待测",
        "扣囊皮、附件和氦，仅计一次",
    )
    for key, cat, label, limit in [
        ("hardware_thrust", "hot_thrust", "逐桨热态持续推力", CAP / 4),
        ("collective", "hot_collective", "四桨同时工作的整机推力", CAP),
    ]:
        complete, value = count(cat)
        n = min(sheet.group(cat).values(), default=None)
        if n is not None:
            value += f" · 最低下界 {n:.4f} N"
        add(
            key,
            label,
            complete and n >= limit,
            value,
            f"设计假设每项 ≥{limit:.3f} N，低于此值须重算",
        )
    try:
        measured = measured_balance(sheet)
    except DATA_ERRORS:
        measured = None
    if measured:
        kg, required, surplus = measured
        ok = 0 < kg <= 29 and required > 0 and surplus >= 0
        detail = f"{kg:.4f} kg · 需 {required:.3f} N · 余 {surplus:+.3f} N"
    else:
        ok = False
        detail = "测量项未齐，不用设计值补齐"
    add(
        "measured_balance",
        "实物质量与静力复算",
        ok,
        detail,
        "≤29 kg 且保留 10% 后垂向余力 ≥0",
    )
    return checks


HISTORIC = {"axial", "off_axis", "limits", "reserve", "connection_angle"}


def _candidate(base, kg):
    if kg is None:
        raise ValueError("质量账无效")
    counts = verify_candidate(base / "results" / "u14", kg)
    rows = [
        Check(
            "u14_archive",
            "U14 档案完整性",
            True,
            "324 维修 + 147 起降 + 52 静力",
            "摘要、逐桨、工况与哈希一致",
            "results/u14",
        )
    ]
    for name, label in [
        ("light", "U14c 维修基准"),
        ("light_stress", "U14c 重量与净提力偏差"),
        ("cpaired", "U14c 每架增 10 g 且净提力少 1 N"),
        ("csevere", "U14c 每架增 30 g 且净提力少 2 N"),
        ("operations", "U14c 宽槽起降与恢复"),
        ("unsettled", "U14c 失链后未等待平稳就下降"),
        ("weaker", "U14c 推力降额 5%"),
        ("loss", "U14c 单机永久失推"),
    ]:
        ok, n = counts[name]
        rows.append(
            Check(
                "u14_" + name,
                label,
                ok == n,
                f"{ok}/{n}",
                "覆盖所测工况或有独立验证的安全处置",
                "results/u14",
            )
        )
    return rows


def mass_budget(sheet, items):
    """Partial weighing changes only the budget for the unweighed aircraft."""
    masses = sheet.group("aircraft_mass")
    count = 6 - len(masses)
    available = (
        29000 - (sum(items.values()) - items["机身含电池"] + 0.015 - 0.150) * 1000
    )
    balance_g = available - sum(masses.values())
    return dict(
        basis="U14c · 其余部件按设计质量，仅作称重初筛",
        reviewed=len(masses),
        unweighed=count,
        gross_airframe_budget_g=number(available),
        remaining_g=number(balance_g),
        unweighed_at_design_margin_g=number(
            balance_g - count * items["机身含电池"] * 1000 / 6
        ),
        remaining_per_aircraft_g=number(balance_g / count) if count else None,
    )


def evaluate(root: Path | None = None, evidence: Path | None = None) -> Readiness:
    base = Path(root) if root is not None else ROOT
    local = Path(root) if root is not None else RUNS.parent
    evidence = (
        Path(evidence)
        if evidence is not None
        else local / "output" / "实物采集" / "实测记录.csv"
    )
    checks = []
    screen = ()
    candidate_screen = ()
    budget = {}
    kg = None
    try:
        ledger = mass_ledger(base / "inputs" / "mass.csv")
        screen = tuple(balance(ledger))
        candidate_screen = tuple(balance(ledger, 0.015 - 0.150))
        kg = number(sum(ledger.values()))
        detail = f"{kg:.6f} kg"
    except DATA_ERRORS as exc:
        detail = f"缺失或异常 · {exc}"
    checks.append(
        Check(
            "mass",
            "U13 设计带件质量",
            kg is not None and 0 < kg <= 29,
            detail,
            "≤29 kg",
            "inputs/mass.csv",
        )
    )
    try:
        if kg is None:
            raise ValueError("无有效质量账")
        checks.extend(_archive(base, kg))
    except DATA_ERRORS as exc:
        for key in (
            "archive",
            "axial",
            "off_axis",
            "limits",
            "reserve",
            "connection_angle",
        ):
            checks.append(
                Check(
                    key,
                    key,
                    False,
                    f"无法交叉核验 · {exc}",
                    "需完整有效归档",
                    "results/u13",
                )
            )
    try:
        checks.extend(_candidate(base, kg))
    except DATA_ERRORS as exc:
        checks.append(
            Check(
                "u14_archive",
                "U14 档案完整性",
                False,
                str(exc),
                "需完整有效归档",
                "results/u14",
            )
        )
    sheet = read_sheet(evidence)
    if kg is not None and not sheet.errors:
        try:
            budget = mass_budget(sheet, ledger)
        except DATA_ERRORS:
            sheet.errors.append("称重总和超出有效范围")
    checks.extend(_physical(sheet))
    # A historical failure remains visible but does not veto a new design.
    blocked = any(not c.passed for c in checks if c.key not in HISTORIC)
    return Readiness(
        "L2_SIMULATION_ONLY" if blocked else "AWAIT_INDEPENDENT_REVIEW",
        "BLOCKED" if blocked else "REVIEW_ONLY",
        tuple(checks),
        screen,
        tuple(sheet.errors),
        candidate_screen,
        budget,
    )


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Read-only Tianshu evidence screen")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--evidence", type=Path)
    args = parser.parse_args(argv)
    result = evaluate(evidence=args.evidence)
    if args.json:
        print(
            json.dumps(result.as_dict(), ensure_ascii=False, indent=2, allow_nan=False)
        )
    else:
        print(f"{result.status}  stage={result.stage}  本程序无放飞权限")
        for c in result.checks:
            mark = "PASS" if c.passed else "BLOCK"
            if c.key in HISTORIC:
                mark = "BASE+" if c.passed else "BASE-"
            print(f"{mark:5} {c.label}  {c.value}  ({c.limit})")
        for r in result.static_screen:
            print(
                f"U13 理想静力  装 {r['installed']} 架，{r['operating']} 架供力  "
                f"保留 10% 后余 {r['reserved_surplus_N']:+.3f} N"
            )
        for r in result.candidate_screen:
            print(
                f"U14c 理想静力  装 {r['installed']} 架，{r['operating']} 架供力  "
                f"保留 10% 后余 {r['reserved_surplus_N']:+.3f} N"
            )
        b = result.weight_budget
        if b:
            print(
                f"已复核机体 {b['reviewed']}/6，未称机体可分配 {b['remaining_g']:.1f} g。"
                f"若未称机体及其他部件均按设计值，整机质量预算差额 {b['unweighed_at_design_margin_g']:+.1f} g"
            )
        for error in result.evidence_errors:
            print("记录异常", error)
    return 2 if result.status == "BLOCKED" else 0


if __name__ == "__main__":
    raise SystemExit(main())
