"""Candidate MuJoCo R6 tool. Install once before model compilation."""

from xml.etree import ElementTree as E


def install(root, force=10.0, gap_mm=0.35, mu=0.6, lip=True):
    tcp = root.find(".//body[@name='tcp0']")
    assert 0 < force <= 10.4 and 0 < gap_mm < 2 and len(tcp.findall("body")) == 2
    for pad in tcp.findall("body"):
        sign = 1 if float(pad.get("pos").split()[0]) > 0 else -1
        j = pad.find("joint")
        j.set("stiffness", "200")
        j.set("springref", str(0.008 + force / 200))
        geom = pad.find("geom")
        geom.set("friction", f"{mu} .004 .0001")
        if lip:
            for x, z, hx, hz, grams in [
                (0, -0.0195, 0.002, 0.0015, 1.0),
                (-sign * 0.0035, -0.021 - gap_mm * 0.001, 0.0045, 0.001, 1.0),
            ]:
                at = dict(geom.attrib)
                at.update(
                    size=f"{hx} .010 {hz}", pos=f"{x} 0 {z}", mass=str(grams / 1000)
                )
                E.SubElement(pad, "geom", at)
    root.find(".//body[@name='object']/geom").set("friction", f"{mu} .004 .0001")
    # mass allocation incl. springs, guides and attachments, 12 g total
    i = tcp.find("../inertial")
    if i is None:
        i = root.find(".//body[@name='j5']/inertial")
    if i is None:
        i = tcp.find("inertial")
    i.set("mass", str(float(i.get("mass")) + (0.008 if lip else 0.012)))


def opening_drive(t, closing_at, powered, release_verified=False, F=10.0):
    # replaces the old positive grasp command. Never add active squeeze.
    if not powered:
        return 0.0
    if release_verified:
        return -12.0
    u = max(0.0, min(1.0, (t - closing_at) / 0.25))
    return -(F + 1.6) * (1 - u)
