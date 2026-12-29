"""Recompute activation and corroboration delays from the NIST experimental files."""
import argparse
import csv
import hashlib
import re
import urllib.request
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
REV = "ae8a6fca191222d2c047903bdcf61fb49bfb3f41"
BASE = f"https://raw.githubusercontent.com/firemodels/exp/{REV}/NIST_Smoke_Alarms/"
# NIST TN 1455, Table 11. Groups are joint fuel/room scenarios.
GROUPS = {"chair_living": ["SDC02", "SDC10", "SDC33", "SDC35"],
          "mattress_bedroom": ["SDC05", "SDC07", "SDC38", "SDC39"]}


def verify_files(download):
    for line in (ROOT / "checksums.sha256").read_text("ascii").splitlines():
        expected, name = line.split()
        path = ROOT / name
        if not path.exists() and download:
            with urllib.request.urlopen(BASE + name, timeout=60) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Remote checksum mismatch for {name}")
            path.write_bytes(data)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {name}")


def write(name, rows):
    with (ROOT / (name + ".csv")).open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def records():
    with (ROOT / "Activation_Times.csv").open(newline="") as f:
        header, values = csv.reader(f)
    assert len(header) == len(set(header)) == len(values)
    assert header[0] == "Act" and values[0] == "-1"  # metadata, not an alarm
    for label, t in zip(header[1:], values[1:]):
        trial, typ, sensor, loc = re.fullmatch(r"(SDC\d\d)-(Ion|Pho)([1-4])([A-E])", label).groups()
        assert int(t) >= 0
        yield dict(trial=trial, type=typ, sensor=sensor, loc=loc, time=int(t), label=label)


def check_digital(trial, first_loc, events):
    # Appendix A's Dalarm labels. SDC33/35 use channel suffix D at position E.
    if trial in ("SDC33", "SDC35"):
        cols = ["DiIo2D", "DiIo4D", "DiPh2D"]
    elif trial in ("SDC38", "SDC39"):
        cols = ["DiIo2B", "DiIo4B", "DiPh2B"]
    else:
        cols = ["DiIon2", "DiIon4", "DiPho2"]
    with (ROOT / f"NIST_Smoke_Alarms_{trial}.csv").open(newline="") as f:
        series = list(csv.DictReader(f))
    times = [float(x["TIME"]) for x in series]
    assert all(a < b for a, b in zip(times, times[1:]))
    for col, channel in zip(cols, ["Ion2", "Ion4", "Pho2"]):
        label = trial + "-" + channel + first_loc
        tabulated = next(x["time"] for x in events if x["label"] == label)
        crossings = {}
        for threshold in (1, 4, 7):
            row = next(x for x in series if abs(float(x[col])) >= threshold)
            crossings[f"abs_{threshold}v_s"] = float(row["TIME"])
        yield dict(trial=trial, label=label, column=col, table_s=tabulated,
                   **crossings, matches=all(v == tabulated for v in crossings.values()),
                   median_step_s=median(b-a for a,b in zip(times,times[1:])))


def summarize(events):
    waits, trials, pairs, paired, digital = [], [], [], [], []
    for trial in sorted({x["trial"] for x in events}):
        group = next(k for k, v in GROUPS.items() if trial in v)
        g = sorted((x for x in events if x["trial"] == trial), key=lambda x: (x["time"], x["label"]))
        first = g[0]
        t0 = first["time"]
        changed = next(x for x in g if x["loc"] != first["loc"])
        different = next(x for x in g if x["type"] != first["type"])
        same_site_other = next(x for x in g if x["loc"] == first["loc"] and x["type"] != first["type"])
        sites = sorted({x["loc"] for x in g})
        waits.append(dict(trial=trial, group=group, n_locations=len(sites),
                          first_label=first["label"], first_location_s=t0, second_label=g[1]["label"],
                          wait_record_s=g[1]["time"]-t0, second_location_label=changed["label"],
                          second_location_s=changed["time"], wait_second_location_s=changed["time"]-t0,
                          other_type_label=different["label"], wait_other_type_s=different["time"]-t0,
                          wait_same_site_other_type_s=same_site_other["time"]-t0))
        digital.extend(check_digital(trial, first["loc"], g))
        ion, pho = ([x["time"] for x in g if x["type"] == typ] for typ in ("Ion", "Pho"))
        trials.append(dict(trial=trial, group=group, n_ion=len(ion), n_photo=len(pho),
                           min_ion=min(ion), min_photo=min(pho), delta_min=min(pho)-min(ion)))
        deltas = []
        for loc in sites:
            i, p = (min((x["time"] for x in g if x["loc"] == loc and x["type"] == typ),
                        default=None) for typ in ("Ion", "Pho"))
            delta = None if i is None or p is None else p-i
            pairs.append(dict(trial=trial, loc=loc, Ion=i, Pho=p, delta=delta))
            if delta is not None:
                deltas.append(delta)
        paired.append(dict(trial=trial, n_pairs=len(deltas), median_delta=median(deltas),
                           photo_earlier=sum(x < 0 for x in deltas), ties=deltas.count(0)))
    summary = []
    for label, rows in [("all", waits), *[(k, [x for x in waits if x["group"] == k]) for k in GROUPS],
                        ("exclude_SDC10", [x for x in waits if x["trial"] != "SDC10"])]:
        for key in ("wait_record_s", "wait_second_location_s", "wait_other_type_s", "wait_same_site_other_type_s"):
            v = [x[key] for x in rows]
            summary.append(dict(group=label, metric=key, n=len(v), minimum=min(v), median=median(v),
                                maximum=max(v), **{f"within_{s}s":sum(t <= s for t in v)
                                                   for s in (5, 10, 20, 30, 60)}))
    write("activation_long", events)
    write("activation_trial_summary", trials)
    write("paired_locations", pairs)
    write("paired_sensor_summary", paired)
    write("trial_evidence_wait", waits)
    write("digital_audit", digital)
    write("group_summary", summary)
    print("Digital channels matching at all three thresholds", sum(x["matches"] for x in digital), "/", len(digital))
    print("Trial medians (s)", {k:median(t[k] for t in trials) for k in ("min_ion","min_photo","delta_min")})
    print("Complete site pairs", sum(x["n_pairs"] for x in paired), "out of", len(pairs))
    print((ROOT/"group_summary.csv").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="Fetch only missing raw CSV files")
    verify_files(parser.parse_args().download)
    summarize(list(records()))
