"""Read local evidence for six proposed aircraft without opening any device.

A complete sheet still requires qualified review of the underlying recordings.
All comparisons use upper masses and lower forces. No extrapolation from
fewer than six units, and no per-rotor estimate from collective / 4.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path

G = 9.80665
CAP = 23.444
UNITS = tuple(f"F450-{i:02}" for i in range(1, 7))
CHANNELS = tuple(f"{unit}-R{j}" for unit in UNITS for j in range(1, 5))
PATHS = tuple(f"L80-{j:02}" for j in range(1, 7))
FIELDS = (
    "category",
    "item",
    "unit",
    "说明",
    "value",
    "uncertainty",
    "instrument",
    "date",
    "record",
    "operator",
    "reviewer",
    "reviewed",
    "start_V",
    "hot_V",
    "current_A",
    "temp_C",
    "duration_s",
    "notes",
)
TESTS = {
    "first_articles": "15 款首样的 206 项首检、试配与偏差处置",
    "frame": "真实框管、六座、主索、四支与整机受力路径",
    "anti_fall": "独立防坠与单机失推的安全处置，正常双钩零承载",
    "grip": "掉电保夹、锁止、5 N 横向冲击和防脱",
    "synchronizer": "如采用夹爪同步器，核对质量、回差、刚度、阻尼及行程",
}
SAFETY = {
    "sensors": "六机传感器、水平校验、固件配置和解锁互锁",
    "power": "电池监测、低压保护、供电隔离与异常处置",
    "estop": "独立安全链、急停与恢复演练，验证断电时的防坠措施",
    "loss": "失链、延迟、定位丢失与指令过期",
    "indoor": "室内定位、限高限域、人员隔离和安全区",
    "hil": "拆桨硬件在环与飞控适配、实测参数回放",
    "review": "独立安全评审记录，另行签发试验许可",
}


def requirements():
    for i in UNITS:
        yield (
            "aircraft_mass",
            i,
            "g",
            "机体含电池、桨及实际装机电子件，不含另计的机端与主索",
        )
    yield (
        "balloon_net_lift",
        "main",
        "N",
        "仅囊皮、囊上附件及氦气的向上净力，扣测具，不含框架",
    )
    yield "balloon_mass", "main", "g", "囊皮、附件和氦的质量合计，核对 29 kg 总账"
    yield (
        "platform_mass",
        "common",
        "g",
        "公共平台含框架、臂、工件及全部平台端附件，排除气囊和六机组件",
    )
    for i in UNITS:
        yield (
            "interface_mass",
            i,
            "g",
            "机端接口、关节和对应主绳等，不与机体及公共平台重复",
        )
    for i in UNITS:
        yield "hot_collective", i, "N", "同机四桨同时工作时的低压热态持续总推力下界"
    for i in CHANNELS:
        yield "hot_thrust", i, "N", "单桨低压热态持续推力下界，不得用整机推力除以四"
    for i in PATHS:
        yield (
            "structure_bench",
            i,
            "pass",
            "逐座全路径承力、滑移、冲击、防脱和疲劳审查记录",
        )
    for i, desc in TESTS.items():
        yield "structure_bench", i, "pass", desc
    for i, desc in SAFETY.items():
        yield "flight_safety", i, "pass", desc


SPEC = {(c, i): (u, hint) for c, i, u, hint in requirements()}


def template(stream):
    writer = csv.writer(stream)
    writer.writerow(FIELDS)
    for key, (unit, hint) in SPEC.items():
        writer.writerow([*key, unit, hint] + [""] * (len(FIELDS) - 4))


def number(value):
    n = float(value)
    if not math.isfinite(n):
        raise ValueError("数值无效")
    return n


def check_record(directory, row, sheet_path=None):
    """Validate the metadata and presence of a local attachment, not its truth."""
    if row["reviewed"].lower() != "yes":
        raise ValueError("待复核")
    for field in ("instrument", "operator", "reviewer", "record"):
        if row[field].casefold() in {
            "",
            "no",
            "na",
            "none",
            "待填",
            "replace-with-record",
            "-",
        }:
            raise ValueError(f"缺 {field}")
    if row["operator"].casefold() == row["reviewer"].casefold():
        raise ValueError("记录与复核须分开")
    try:
        day = date.fromisoformat(row["date"])
    except ValueError as e:
        raise ValueError("日期须为 YYYY-MM-DD") from e
    if day > date.today():
        raise ValueError("日期在未来")
    name = Path(row["record"])
    if (
        name.anchor
        or ".." in name.parts
        or ":" in row["record"]
        or row["record"].startswith(("/", "\\"))
    ):
        raise ValueError("限本表目录下的相对文件名")
    path = (directory / name).resolve()
    if (
        not path.is_relative_to(directory)
        or not path.is_file()
        or path.stat().st_size == 0
    ):
        raise ValueError("原始记录不存在或为空")
    if sheet_path is not None and path.samefile(sheet_path):
        raise ValueError("不能以表格本身作为证据")
    if row["unit"] == "pass":
        if row["value"] != "1" or row["uncertainty"]:
            raise ValueError("需独立验收合格记录，填 1")
        return 1.0
    u = number(row["uncertainty"])
    v = number(row["value"])
    if not 0 < u < v:
        raise ValueError("须记录大于零且小于读数的不确定度")
    if row["category"] in ("hot_thrust", "hot_collective"):
        start, hot, amp, temp, duration = (
            number(row[k])
            for k in ("start_V", "hot_V", "current_A", "temp_C", "duration_s")
        )
        if not (
            0 < hot <= start and hot <= 11.8 and amp > 0 and temp > 0 and duration > 0
        ):
            raise ValueError("低压热态记录与设计工况不符")
    bound = v + u if row["unit"] == "g" else v - u
    return number(bound)


@dataclass
class Sheet:
    entries: dict[tuple[str, str], float]
    errors: list[str]
    source: str

    def group(self, category):
        return {i: v for (c, i), v in self.entries.items() if c == category}


def read_sheet(path: Path) -> Sheet:
    out = Sheet({}, [], path.name)
    if not path.is_file():
        return out
    try:
        directory = path.resolve().parent
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream, strict=True)
            if tuple(reader.fieldnames or ()) != FIELDS:
                raise ValueError("表头或列序不符")
            seen = set()
            for row in reader:
                if None in row or None in row.values():
                    raise ValueError(f"行 {reader.line_num} 列数不符")
                row = {k: value.strip() for k, value in row.items()}
                key = row["category"], row["item"]
                if key in seen or key not in SPEC or SPEC[key][0] != row["unit"]:
                    raise ValueError(f"行 {reader.line_num} 重复、编号未知或单位错误")
                seen.add(key)
                if not any(row[f] for f in FIELDS[4:-1]):
                    continue
                try:
                    out.entries[key] = check_record(directory, row, path)
                except (OSError, ValueError, RuntimeError) as exc:
                    out.errors.append(f"行 {reader.line_num} {key[1]} · {exc}")
            if not seen:
                raise ValueError("实测表只有表头")
    except (OSError, UnicodeError, csv.Error, ValueError, RuntimeError) as exc:
        out.entries.clear()
        out.errors.append(str(exc))
    return out


def measured_balance(sheet: Sheet):
    """Calculate only for the complete configuration. The gas is counted once."""

    def total(key):
        return sum(sheet.group(key).values())

    cats = {
        "aircraft_mass",
        "interface_mass",
        "platform_mass",
        "balloon_net_lift",
        "balloon_mass",
        "hot_thrust",
        "hot_collective",
    }
    if sheet.errors or not {k for k in SPEC if k[0] in cats} <= sheet.entries.keys():
        return None
    outside = (
        total("aircraft_mass") + total("interface_mass") + total("platform_mass")
    ) / 1000
    kg = outside + total("balloon_mass") / 1000
    required = outside * G - total("balloon_net_lift")
    individual = sheet.group("hot_thrust")
    total_available = sum(
        min(
            sheet.group("hot_collective")[unit],
            sum(individual[f"{unit}-R{j}"] for j in range(1, 5)),
        )
        for unit in UNITS
    )
    return tuple(map(number, (kg, required, 0.90 * total_available - required)))
