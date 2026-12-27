"""Check the public L2 R1 archive and optionally create a local work folder."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
from collections import Counter
from pathlib import Path
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "manufacturing" / "L2-R1" / "Tianshu-U13-L2-R1.zip"
WORK = ROOT / "output" / "CNC-L2-R1"
SHA = "bbe2c160e5dae72ae96b6fe6017e5e378d3a9b8ab7ee10f72248a0420b926e7d"
PREFIX = "天枢_U13_L2_R1/"
CODES = (
    *(f"L80-L2-0{i}" for i in range(1, 6)),
    *(f"BX2-{code}-R1" for code in ("G01", "C02", "C03", "S04", "P05", "P06")),
    "TS-F02-03-R1",
    "TS-F02-04-R1",
    "BX2-D07-R1",
    "BX2-D08-R1",
)
GROUPS = {"平台样段": 21, "机械臂接口": 91, "机端牵引": 72, "机械臂扁位": 22}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def rows(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline="")))


def verify(path=FILE):
    raw = path.read_bytes()
    require(digest(raw) == SHA, "ZIP SHA-256 不符")
    sidecar = path.with_suffix(".zip.sha256").read_text(encoding="ascii").strip()
    require(sidecar == f"{SHA}  {path.name}", "外部校验清单不符")
    with ZipFile(io.BytesIO(raw)) as z:
        names = z.namelist()
        require(len(names) == len(set(names)) == 58, "文件数量错误或重名")
        require(all(n.startswith(PREFIX) for n in names), "根目录错误")
        content = {n.removeprefix(PREFIX): z.read(n) for n in names}
    lines = content["SHA256SUMS.txt"].decode("utf-8-sig").splitlines()
    sums = {n: h for h, n in (line.split(None, 1) for line in lines)}
    require(
        len(lines) == len(sums) == 57
        and sums.keys() == content.keys() - {"SHA256SUMS.txt"},
        "内部清单不齐",
    )
    for name, h in sums.items():
        require(digest(content[name]) == h, "内部摘要错误 " + name)
    bom = rows(content["首件加工清单.csv"])
    require(Counter(r["图号"] for r in bom) == Counter(CODES), "图号不符")
    parts = set()
    for r in bom:
        code = r["图号"]
        require(r["加工数量"] == "1" and r["版本"] == "R1", code + " 数量或版本错误")
        for ext, field, checksum in (
            ("step", "单件STEP", "单件STEP校验"),
            ("pdf", "受控图纸", "单图PDF校验"),
        ):
            name = f"01_逐件加工/{code}.{ext}"
            require(r[field] == name and r[checksum] == sums[name], code + " 图模不符")
            parts.add(name)
    require(parts == {k for k in sums if k.startswith("01_逐件加工/")}, "加工目录不符")
    checks = rows(content["02_检验/首件检验汇总.csv"])
    require(Counter(r["分区"] for r in checks) == GROUPS, "首检分区不符")
    require(
        len({(r["分区"], r["分区检验序号"]) for r in checks}) == 206, "首检编号重复"
    )
    require(
        all(r["判定"] == "待实测" and not r["实测或证据"] for r in checks),
        "空表已有实测值",
    )
    fit = rows(content["02_检验/检验表.csv"])
    require(
        len(fit) == 72
        and {r["编号"] for r in fit}
        == {r["分区检验序号"] for r in checks if r["分区"] == "机端牵引"},
        "Fit02 分表错误",
    )
    return content, bom, checks


def write_csv(path, head, data=()):
    with path.open("x", encoding="utf-8-sig", newline="") as out:
        w = csv.writer(out)
        w.writerow(head.split(","))
        w.writerows(data)


def prepare(work=WORK, path=FILE):
    # Extraction uses only bytes authenticated against the published R1 digest.
    content, bom, checks = verify(path)
    if work.parent.resolve() != work.parent.absolute():
        raise ValueError("工作区父目录不能指向别处")
    work.mkdir(parents=True, exist_ok=False)
    copy = work / "受控副本"
    records = work / "记录"
    (records / "原始证据").mkdir(parents=True)
    for name, raw in content.items():
        dst = copy / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(raw)
    for name in ("首件检验汇总.csv", "D轴双向配合记录.csv", "检验表.csv"):
        (records / name).write_bytes(content["02_检验/" + name])
    write_csv(
        records / "逐件状态.csv",
        "图号,零件,版本,样件号,状态,阻断或依据,责任人,复核人,日期",
        (
            [r["图号"], r["零件"], r["版本"], "", "HOLD", "待实测", "", "", ""]
            for r in bom
        ),
    )
    write_csv(
        records / "证据索引.csv",
        "分区,分区检验序号,项目,证据相对路径,校准记录,不确定度及单位,复核人,复核日期",
        (
            [r["分区"], r["分区检验序号"], r["检验项目"], "", "", "", "", ""]
            for r in checks
        ),
    )
    write_csv(
        records / "整改复验.csv",
        "问题编号,图号,批号,检验序号,图纸依据,初测与偏差,隔离措施,责任人,批准方案,复验结果,证据,复核人,日期",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prepare", action="store_true", help="首次创建本地工作副本与登记表"
    )
    args = parser.parse_args()
    try:
        if args.prepare:
            prepare()
            print("工作目录", WORK)
        else:
            verify()
    except FileExistsError:
        print(
            "HOLD · 工作目录已存在，未覆盖。请使用原记录，不带 --prepare 可复核 ZIP。"
        )
        return 2
    except (OSError, ValueError, KeyError, BadZipFile, csv.Error) as e:
        print("HOLD · 校验或工作区准备失败", e)
        return 2
    print("ZIP SHA-256", SHA)
    print("资料完整 · 57/57 文件 · 15 对 STEP/PDF，各 1 件 · 206 项首检模板均待实测")
    print("仅检查资料。仅限 L2 离机、断电、无载首件。未判定实物合格。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
