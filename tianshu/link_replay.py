"""Offline six-aircraft allocation replay with WS63 stop-and-wait timing."""

from __future__ import annotations

import statistics

import numpy as np

from tianshu.roles import Exchange

TICK_US = 2_000
TIMEOUT_US = 120_000
WATCHDOG_US = 150_000
SLEEP_US = 20_000
ROUND_PAUSE_US = 700_000  # ten 10 ms log pauses and one 600 ms pause


def replay(samples_us: tuple[int, ...]) -> dict:
    """Apply snapshots of Exchange after simulated ACKs, never to hardware.

    A sample of zero models the full 120 ms timeout and clears the held
    allocation. Retain the newest acknowledged snapshot for at most 150 ms
    from its request. At 2 ms ticks, apply all six components atomically.
    Fixed synthetic inputs expose conservation and stale-data behavior.
    RTT controls confirmation time only. Scheduler and UART overhead are
    unknown, so this does not reconstruct flight or exact board timestamps.
    """
    if any(type(x) is not int or not 0 <= x <= TIMEOUT_US for x in samples_us):
        raise ValueError("Expected integer RTTs in 0..120000 us, zero for timeout")
    allocator = Exchange(dict(cap=23.444, roles="auto", guard=0.09), TICK_US / 1e6)
    force = np.full(6, 7.0)
    actual = np.full(6, 20.0)
    demand = np.array([21.4, 19.0, 19.0, 19.0, 19.0, 19.0])
    request = now = ack_count = active_ticks = timeouts = expiries = 0
    held = np.zeros(6)
    expires = None
    first_apply = None
    max_error = total_l1 = 0.0
    # Each request uses the latest available tick. A non-aligned reply can
    # only be applied at the next tick. Iterate once more for a silent tail.
    for i in range(len(samples_us) + 1):
        tail = i == len(samples_us)
        if tail:
            stop = (expires + TICK_US) if expires is not None else now
        else:
            rtt = samples_us[i]
            reply = request + (rtt or TIMEOUT_US)
            stop = reply + SLEEP_US
            if (i + 1) % 100 == 0 and i + 1 < len(samples_us):
                stop += ROUND_PAUSE_US
        while now < stop:
            proposed = allocator.step(now / 1e6, force, actual, demand)
            if not tail and now <= request < now + TICK_US:
                snapshot = proposed.copy()
            if expires is not None and now >= expires:
                expiries += 1
                held.fill(0)
                expires = None
            if not tail and reply <= now < reply + TICK_US:
                if rtt:
                    held = snapshot
                    expires = request + WATCHDOG_US
                    ack_count += 1
                    if first_apply is None:
                        first_apply = now
                else:
                    held.fill(0)
                    expires = None
                    timeouts += 1
            active_ticks += int(expires is not None)
            total_l1 += float(np.abs(held).sum())
            max_error = max(max_error, abs(float(held.sum())))
            now += TICK_US
        # The following request may fall between ticks. Keep the snapshot
        # from the last tick until the next exact request boundary.
        if not tail:
            request = stop
            if request < now:
                snapshot = proposed.copy()

    valid = sorted(x for x in samples_us if x)
    rank = (95 * len(samples_us) + 99) // 100
    return {
        "scope": "offline Exchange, fixed synthetic inputs, stop-and-wait, silent tail",
        "attempts": len(samples_us),
        "matched_replies": len(valid),
        "timeout_count": timeouts,
        "watchdog_ms": WATCHDOG_US / 1000,
        "watchdog_expirations": expiries,
        "control_period_ms": TICK_US / 1000,
        "post_reply_sleep_ms": SLEEP_US / 1000,
        "pause_after_100_ms": ROUND_PAUSE_US / 1000,
        "median_rtt_ms": statistics.median(valid) / 1000 if valid else None,
        "p95_rtt_ms": valid[rank - 1] / 1000 if 0 < rank <= len(valid) else None,
        "first_application_us": first_apply,
        "applied_event_count": ack_count,
        "applied_control_ticks": active_ticks,
        "transfer_l1_Ns": total_l1 * TICK_US / 1e6,
        "max_transfer_sum_error_N": max_error,
        "final_neutral": not held.any(),
        "one_way_delay_ms": None,
        "flight_control_authorized": False,
    }
