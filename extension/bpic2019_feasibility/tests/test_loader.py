import sys, io, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import loader

XES = b"""<?xml version="1.0"?><log>
<trace><string key="concept:name" value="100_00001"/><string key="Vendor" value="V1"/><string key="Item Category" value="3-way match, invoice before GR"/>
<event><string key="concept:name" value="Create Purchase Order Item"/><string key="org:resource" value="user_001"/><date key="time:timestamp" value="2018-01-01T10:00:00.000+01:00"/><float key="Cumulative net worth (EUR)" value="10.5"/></event>
<event><string key="concept:name" value="Record Invoice Receipt"/><string key="org:resource" value="batch_00"/><date key="time:timestamp" value="2018-01-05T10:00:00.000+01:00"/></event></trace>
<trace><string key="concept:name" value="100_00002"/><event><string key="concept:name" value="Clear Invoice"/><string key="org:resource" value="NONE"/><date key="time:timestamp" value="2018-02-01T00:00:00.000+01:00"/></event></trace></log>"""

def test_parse(tmp_path):
    f = tmp_path / "x.xes"; f.write_bytes(XES)
    cases, events = loader.parse(str(f))
    assert [c["concept:name"] for c in cases] == ["100_00001", "100_00002"]
    assert cases[0]["Vendor"] == "V1" and cases[1]["Vendor"] is None
    assert len(events) == 3
    assert events[0][:4] == ("100_00001", 0, "Create Purchase Order Item", "user_001")
    assert events[1][1] == 1 and events[2][0] == "100_00002" and events[2][1] == 0
    assert events[0][5] == "10.5"
    assert cases[0]["concept:name"] != "Create Purchase Order Item"  # event attributes never leak into case
