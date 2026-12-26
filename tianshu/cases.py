from tianshu.paths import load_input

base = load_input("control.json")
best = dict(anchor=True, local=8.0, scale=0.05, lag=0.24)
TAGS = {
    12: ("auto", "off", "fixed", "solo", "stress", "angles"),
    13: ("cusp", "relay", "filtered", "plain", "limits13", "angles13"),
}


def job(mode, load, i=0, prefix="", **changes):
    tag = prefix + mode + ("P" if load > 0 else "N") + str(i)
    return (
        base
        | best
        | dict(guard=0.09, name=tag, side=load, seed=511 + i, angle=i * 45, roles=mode)
        | changes
    )


def suite12(tag):
    if tag in ("auto", "fixed", "off"):
        return [job(tag, s, i) for s in (3.0, -3.0) for i in range(8)]
    if tag == "solo":
        return [
            job("auto", s, prefix=f"s{j}", mask=[int(i == j) for i in range(6)])
            for s in (3.0, -3.0)
            for j in range(6)
        ]
    if tag == "stress":
        return [
            job("auto", s, prefix=label, **opt)
            for s in (3.0, -3.0)
            for label, opt in [
                ("fine", dict(dt=0.00025)),
                ("lag10", dict(network_ms=10)),
                ("lag30", dict(network_ms=30)),
                ("loser", dict(offers=[0, 1, 1, 1, 1, 1])),
                ("more", dict(side=1.08 * s)),
            ]
        ]
    if tag == "angles":
        return [
            job("auto", 3.0, prefix="d" + str(a), azimuth=a)
            for a in range(30, 360, 30)
            if a != 180
        ]
    raise KeyError(tag)


def test(law, s, i, tag, **kw):
    change = dict(network_ms=30, seed=531 + i)
    if law != "plain":
        change.update(law=law, lead=0.75, soften=0.32)
    return job("auto", s, i, prefix=tag, **(change | kw))


def suite13(tag):
    if tag in ("cusp", "relay", "filtered", "plain"):
        return [test(tag, s, i, tag) for s in [3.0, -3.0] for i in range(8)]
    if tag == "limits13":
        return [
            test("cusp", s, 0, n, **opt)
            for s in [3.0, -3.0]
            for n, opt in [
                ("sync", dict(network_ms=0)),
                ("twice", dict(order_ms=30)),
                ("halfstep", dict(dt=0.00025)),
                ("absent", dict(offers=[0, 1, 1, 1, 1, 1])),
                ("wait50", dict(network_ms=50)),
            ]
        ]
    if tag == "angles13":
        return [
            test("cusp", 3.0, 0, f"y{a}", azimuth=a)
            for a in range(30, 360, 30)
            if a != 180
        ]
    raise KeyError(tag)
