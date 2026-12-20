"""BPI Challenge 2019 loader: streams the XES (728 MB) into two flat tables, without loading the XML into memory.
  events: one row per event (case, position, activity, user, timestamp, cumulative net worth)
  cases : one row per purchase order item (case attributes)
Usage: python loader.py [xes] [out_dir]   -> events.csv.gz, cases.csv.gz"""
import sys, xml.etree.ElementTree as ET
from pathlib import Path
import pandas as pd

CASE_KEYS = ["concept:name", "Spend area text", "Company", "Document Type", "Sub spend area text", "Purchasing Document", "Purch. Doc. Category name", "Vendor", "Item Type", "Item Category",
             "Spend classification text", "Source", "Name", "GR-Based Inv. Verif.", "Item", "Goods Receipt"]


def parse(xes):
    """Stream the XES; trace-level attributes become a case row, <event> children an event row."""
    cases, events = [], []; case = {}; pos = 0; in_event = False
    for ev, el in ET.iterparse(xes, events=("start", "end")):
        tag = el.tag
        if ev == "start":
            if tag == "trace": case = {}; pos = 0
            elif tag == "event": in_event = True
        elif tag == "event":
            d = {c.get("key"): c.get("value") for c in el}
            events.append((case.get("concept:name"), pos, d.get("concept:name"), d.get("org:resource"), d.get("time:timestamp"), d.get("Cumulative net worth (EUR)")))
            pos += 1; in_event = False; el.clear()
        elif tag == "trace":
            cases.append({k: case.get(k) for k in CASE_KEYS}); el.clear()
        elif not in_event and tag in ("string", "boolean") and el.get("key") in CASE_KEYS:
            case[el.get("key")] = el.get("value")
    return cases, events


def main(xes, out):
    cases, events = parse(xes); out = Path(out); out.mkdir(parents=True, exist_ok=True)
    C = pd.DataFrame(cases).rename(columns={"concept:name": "case_id"})
    E = pd.DataFrame(events, columns=["case_id", "pos", "activity", "user", "ts", "net_worth"]); E["ts"] = pd.to_datetime(E.ts, utc=True, format="ISO8601"); E["net_worth"] = pd.to_numeric(E.net_worth)
    C.to_csv(out / "cases.csv.gz", index=False); E.to_csv(out / "events.csv.gz", index=False); print(len(C), "cases", len(E), "events")


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    main(sys.argv[1] if len(sys.argv) > 1 else here.parent / "data/bpic2019/BPI_Challenge_2019.xes", sys.argv[2] if len(sys.argv) > 2 else here.parent / "data/bpic2019")
