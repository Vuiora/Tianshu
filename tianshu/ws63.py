"""Read the two WS63 bench consoles. No device protocol or flight output."""

from __future__ import annotations

import re
import statistics
import time
from contextlib import ExitStack
from datetime import datetime

from tianshu.paths import RUNS

PORTS = {"COM7": "1-7", "COM15": "1-8"}
EVENT = re.compile(
    rb"WF_(?:STA_READY|AP_READY|PROBE|DURATION|RTT|DONE|NEUTRAL|ACK)(?: -?\d{1,10}){0,3}"
)


def events(data):
    # The SDK boot log can contain identifying data. Do not print or copy it.
    for raw in data.splitlines():
        line = raw.strip()
        if line.startswith(b"WF_"):
            if not EVENT.fullmatch(line):
                raise ValueError("WS63 事件损坏或固件报告错误")
            yield line


def check_capture(sta, ap):
    """Require one complete, ordered, two-sided 3 x 100 acceptance run."""
    client, server = list(events(sta)), list(events(ap))
    # AP may have started before capture. A restart during testing is invalid.
    if server[:1] == [b"WF_AP_READY"]:
        server.pop(0)
    if len(client) != 306 or client[0] != b"WF_STA_READY 0" or client[-1] != b"WF_DONE":
        raise ValueError("COM7 需要一次完整的三轮测试，检查启动、节能状态和结束标记")
    if (
        not re.fullmatch(rb"WF_PROBE \d+", client[1])
        or not 0 < int(client[1].split()[1]) <= 120_000
    ):
        raise ValueError("探测包未通过")
    expected = []
    for seq in range(301):
        target = (37 * seq + 7) % 201 - 100
        expected.append(f"WF_ACK {seq} {target} 64".encode())
        if seq % 100 == 0:
            expected.append(f"WF_NEUTRAL {seq} 0".encode())
    if server != expected:
        raise ValueError("COM15 回执序号、目标值、长度或归零顺序异常")
    samples, durations = [], []
    for index in range(3):
        first = 2 + 101 * index
        duration = client[first].split()
        if len(duration) != 3 or duration[:2] != [b"WF_DURATION", str(index).encode()]:
            raise ValueError("轮次记录异常")
        durations.append(int(duration[2]))
        for line in client[first + 1 : first + 101]:
            seq = len(samples) + 1
            row = line.split()
            if len(row) != 3 or row[:2] != [b"WF_RTT", str(seq).encode()]:
                raise ValueError(f"COM7 第 {seq} 帧丢失、重复或乱序")
            us = int(row[2])
            if not 0 < us <= 120_000:
                raise ValueError(f"COM7 第 {seq} 帧超时或无有效回执")
            samples.append(us)
        if durations[-1] < sum(samples[-100:]):
            raise ValueError("轮次用时小于回包总时间")
    return tuple(samples), tuple(durations)


def summarize(samples, durations):
    # 95th and 285th order statistics for 100 and 300 complete transactions.
    return dict(
        packets=len(samples),
        matched=len(samples),
        median_rtt_ms=statistics.median(samples) / 1000,
        p95_rtt_ms=sorted(samples)[284] / 1000,
        max_rtt_ms=max(samples) / 1000,
        within_15ms=sum(x <= 15_000 for x in samples) / len(samples),
        round_p95_rtt_ms=[
            sorted(samples[i : i + 100])[94] / 1000 for i in (0, 100, 200)
        ],
        neutral_after=[100, 200, 300],
        packets_per_s=round(len(samples) * 1_000_000 / sum(durations), 3),
    )


def collect(ports, timeout_s=120):
    """Only read. Buffer split lines and allow the last AP watchdog event to arrive."""
    buffers = {port: bytearray() for port in PORTS}
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        for name, port in ports.items():
            buffers[name].extend(port.read(8192))
            if len(buffers[name]) > 512_000:
                raise ValueError("串口数据超出本轮预期，请核对端口")
        if (
            b"WF_DONE\r\n" in buffers["COM7"]
            and b"WF_NEUTRAL 300 0\r\n" in buffers["COM15"]
        ):
            break
        time.sleep(0.01)
    else:
        raise TimeoutError("未收齐 COM7 完成标记和 COM15 最终归零，不能沿用历史结果")
    return {
        name: b"\n".join(events(bytes(data))) + b"\n" for name, data in buffers.items()
    }


def listen(timeout_s=120):
    """Opt-in only, on the bench's two known CH340 USB ports."""
    import sys

    if timeout_s <= 0:
        raise ValueError("监听时长必须大于零")
    try:
        import serial
        from serial.tools import list_ports
    except ImportError:
        raise ValueError(
            "USB 监听需要 pyserial，运行 python -m pip install pyserial"
        ) from None
    found = {
        p.device: p.location
        for p in list_ports.comports()
        if (p.vid, p.pid) == (0x1A86, 0x7523)
    }
    if any(found.get(name) != loc for name, loc in PORTS.items()):
        raise ValueError("与台架登记的 COM7/COM15 和 USB 位置不符，未打开端口")
    with ExitStack() as stack:
        ports = {}
        for name in PORTS:
            port = serial.Serial(None, 115200, timeout=0)
            port.dtr = port.rts = False
            port.port = name
            port.open()
            ports[name] = stack.enter_context(port)
        print(
            "已监听两板。只接 USB 时先复位 COM15，等热点启动后复位 COM7 一次。",
            file=sys.stderr,
            flush=True,
        )
        data = collect(ports, timeout_s)
    folder = RUNS / "ws63" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    folder.mkdir(parents=True)
    for name, trace in data.items():
        (folder / f"{name}.log").write_bytes(trace)
    return folder
