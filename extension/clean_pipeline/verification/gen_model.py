"""JSON -> UPPAAL model generator (deterministic: same JSON and parameters give byte-identical XML).

Reads results/verification_inputs.json (policies_to_verify) and writes
  model.xml           SMC network (stochastic outcomes, value bookkeeping)
  model_symbolic.xml  same network without random()/double (symbolic A[] / E<> queries cannot call random())
Both contain the templates Router_fixed, Router_icies, Router_vor, Reviewer; the `system` line picks the router of one config.

Abstraction: orders are counts per class per day (a class = a slice of an escalated band by calibrated p). A day is DL = RT*C + 1 time units,
a review takes RT = 2, so at most C reviews fit in a day (the capacity bound is a consequence of the timing, which property 1 checks)."""
import argparse, json
from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape

POLICY_KEYS = {"fixed": "fixed_0.50_0.75", "icies": "icies_0.30_0.70", "vor": "value_of_review_on_0.50_0.75", "vorr": "value_of_review_on_0.50_0.75"}   # vorr = robust rule, same class table as vor
DELTA = 50                         # milli: half-width of the accuracy interval of the robust rule (0.05)
REVIEWERS = {"ref": (0.95, 0.70, 0.10), "worst": (0.95, 0.60, 0.20)}
LOWACC = 800                       # milli: "effective accuracy below 0.8"


@dataclass(frozen=True)
class Config:
    model: str = "lgbm_balanced"
    fs: str = "A"
    policy: str = "vor"            # fixed | icies | vor | vorr (robust value-of-review rule)
    load: float = 1.0              # load target (selects C)
    reviewer: str = "ref"          # ref | worst
    mode: str = "auto"             # auto (band action) | unreviewed (no action)
    medium_action: str = "band"
    oneday: bool = False           # SMC runs simulate ONE day drawn from the arrival table (for per-day probabilities, property P4prime)

    def tag(self):
        return f"{self.model}_{self.fs}_{self.policy}_L{self.load}_{self.reviewer}_{self.mode}" + ("_oneday" if self.oneday else "")


def load_policy(ver, cfg):
    for p in ver["policies_to_verify"]:
        if p["model"] == cfg.model and p["feature_set"] == cfg.fs and p["label"] == POLICY_KEYS[cfg.policy]:
            return p
    raise KeyError(cfg)


def params(ver, cfg):
    """All numbers that enter the model, as plain ints/floats (milli-units for probabilities)."""
    pol = load_policy(ver, cfg)
    cost = ver["cost_model"]; fm = float(ver["cost_variants"]["existing"])
    CL, CI = cost["late_cost"], cost["intervention_cost"]
    gain = {"MEDIUM": round(CL * (1 - fm) - CI), "HIGH": round(CL * (1 - cost["high_residual_factor"]) - CI)}
    cls = pol["classes"]
    a0, amin, k = REVIEWERS[cfg.reviewer]
    d = {"C": int(pol["capacity_C_by_load_target"][str(cfg.load)]), "DAYS": int(pol["days"]), "NC": len(cls), "CI": int(CI),
         "GC": [gain[c["band"]] for c in cls], "PM": [round(1000 * c["p_mean"]) for c in cls], "LR": [round(c["late_rate"], 6) for c in cls],
         "DEF": [0 if cfg.mode == "unreviewed" else (1 if (c["band"] == "HIGH" or cfg.medium_action == "band") else 0) for c in cls],
         "A0": round(1000 * a0), "AMIN": round(1000 * amin), "KK": round(1000 * k), "CNT": pol["daily_class_counts"],
         "band": [c["band"] for c in cls], "auto": cfg.mode == "auto"}
    return d


def _arr(xs):
    return "{" + ", ".join(str(x) for x in xs) + "}"


def declarations(P, cfg, smc):
    NC, DAYS = P["NC"], P["DAYS"]
    L = []
    L += [f"// generated: {cfg.tag()} ({'SMC' if smc else 'symbolic'}); do not edit by hand", "typedef int[-2000000000, 2000000000] big;",
          f"const int DAYS = {DAYS};", f"const int NC = {NC};", f"const int C = {P['C']};      // review capacity per day (orders)",
          "const int RT = 2;           // time units per review", "const int DL = RT * C + 1;  // day length: at most C reviews fit",
          f"const int CI = {P['CI']};", f"const int A0 = {P['A0']};  const int AMIN = {P['AMIN']};  const int KK = {P['KK']};   // accuracy in milli",
          f"const int LOWACC = {LOWACC};", f"const int DELTA = {DELTA};", f"const bool ROBUST = {'true' if cfg.policy == 'vorr' else 'false'};", f"const int RUNDAYS = {1 if cfg.oneday else DAYS};", f"const bool AUTO = {'true' if P['auto'] else 'false'};   // over-capacity orders get their band action",
          f"const int GC[NC] = {_arr(P['GC'])};     // gain of an intervention on a late order of the class",
          f"const int PM[NC] = {_arr(P['PM'])};     // mean calibrated p of the class (milli)",
          f"const int DEF[NC] = {_arr(P['DEF'])};   // default action without review (1 = intervene)",
          "const int CNT[DAYS][NC] = {" + ", ".join(_arr(r) for r in P["CNT"]) + "};"]
    if smc: L.append(f"const double LR[NC] = {_arr(P['LR'])};   // late rate of the class")
    L += ["clock t, w;", "int q = 0;          // escalated orders today", "int qlen = 0;       // review queue length at day start",
          "int rq = 0;          // orders waiting for review", "int overflow = 0;    // max(0, qlen - C)", "int reviews_today = 0;", "int acc = 1000;      // today's accuracy (milli)",
          "int undecided = 0;   // orders without decision at the end of the day", "int plan[NC];"]
    if smc:
        L += ["int day = 0; int lowacc_days = 0; int reviews_total = 0;", "int Lt[NC]; int Ot[NC];     // late / on-time orders still in the pool", "big val_day = 0; big val_norev = 0; big value_total = 0; big norev_total = 0;",
              "int harm_days = 0; int late_caught = 0; int unnecessary = 0;",
              "int binom(int n, double p) { int s = 0; int j; for (j = 0; j < n; j++) { if (random(1.0) < p) s++; } return s; }"]
    L += ["int accm(int qq) { int e = qq - C; int a; if (e <= 0) return A0; a = A0 - (2 * KK * e + C) / (2 * C); if (a < AMIN) return AMIN; return a; }",
          "void startDay(int i) {", "  int c;", "  q = 0; for (c = 0; c < NC; c++) { q += CNT[i][c]; plan[c] = 0; }",
          "  acc = accm(q);" + (" if (acc < LOWACC) lowacc_days++;" if smc else ""), "  reviews_today = 0; undecided = 0;"]
    if smc:
        L += ["  val_day = 0; val_norev = 0;",
              "  for (c = 0; c < NC; c++) { Lt[c] = binom(CNT[i][c], LR[c]); Ot[c] = CNT[i][c] - Lt[c]; val_norev += DEF[c] * (Lt[c] * GC[c] - Ot[c] * CI); }"]
    L += ["}",
          "void routeFIFO() { qlen = q; rq = q; overflow = (qlen > C) ? qlen - C : 0; }",
          "big VAL(int a, int c) { return a * PM[c] * GC[c] - (1000 - a) * (1000 - PM[c]) * CI - DEF[c] * 1000 * (PM[c] * GC[c] - (1000 - PM[c]) * CI); }",
          "void routeVOR() {",
          "  int c; int j; int best; big bv; int left = C; big V[NC]; int m;",
          "  int cnt = 0;",
          "  for (c = 0; c < NC; c++) { V[c] = VAL(acc, c); }",
          "  if (ROBUST) { for (c = 0; c < NC; c++) { if (VAL(acc - DELTA, c) <= 0 || VAL(acc + DELTA, c) <= 0) V[c] = -1; } }",
          "  for (j = 0; j < NC; j++) {", "    best = -1; bv = 0;",
          "    for (c = 0; c < NC; c++) { if (V[c] > bv && plan[c] == 0 && CNT_today[c] > 0) { best = c; bv = V[c]; } }",
          "    if (best >= 0 && left > 0) {", "      m = CNT_today[best] < left ? CNT_today[best] : left;", "      plan[best] = m; left -= m; cnt += m; V[best] = -1;", "    }", "  }",
          "  qlen = cnt; rq = cnt; overflow = (qlen > C) ? qlen - C : 0;", "}"]
    # CNT_today is the current day's counts; keep a copy so the router functions do not need the index
    L.insert(L.index("void startDay(int i) {"), "int CNT_today[NC];")
    L.insert(L.index("  reviews_today = 0; undecided = 0;"), "  for (c = 0; c < NC; c++) CNT_today[c] = CNT[i][c];")
    # review of one order (SMC: draws outcome) / counter only (symbolic)
    if smc:
        L += ["void reviewStep() {",
              "  int c; int pick = -1; double tot = 0.0; double r; double cum = 0.0; int isl; double pint; int doit;",
              "  for (c = 0; c < NC; c++) tot = tot + (Lt[c] + Ot[c]);",
              "  if (POLICY_VOR) { for (c = 0; c < NC; c++) { if (pick < 0 && plan[c] > 0) pick = c; } if (pick >= 0) plan[pick]--; }",
              "  else { r = random(1.0) * tot; for (c = 0; c < NC; c++) { cum = cum + (Lt[c] + Ot[c]); if (pick < 0 && r < cum) pick = c; } if (pick < 0) pick = NC - 1; }",
              "  if (Lt[pick] + Ot[pick] > 0) {",
              "    isl = (random(1.0) * (Lt[pick] + Ot[pick]) < Lt[pick]) ? 1 : 0;",
              "    if (isl == 1) { Lt[pick]--; pint = acc / 1000.0; } else { Ot[pick]--; pint = 1.0 - acc / 1000.0; }",
              "    doit = (random(1.0) < pint) ? 1 : 0;",
              "    if (doit == 1 && isl == 1) { val_day += GC[pick]; late_caught++; }",
              "    if (doit == 1 && isl == 0) { val_day -= CI; unnecessary++; }", "  }",
              "  rq--; reviews_today++; reviews_total++;", "}",
              "void endDay() {", "  int c;",
              "  for (c = 0; c < NC; c++) { val_day += DEF[c] * (Lt[c] * GC[c] - Ot[c] * CI); }",
              "  if (val_day < val_norev) harm_days++;", "  value_total += val_day; norev_total += val_norev;",
              "  undecided = AUTO ? 0 : rq;", "  day++;", "}"]
    else:
        L += ["void reviewStep() { int c; int pick = -1; if (POLICY_VOR) { for (c = 0; c < NC; c++) { if (pick < 0 && plan[c] > 0) pick = c; } if (pick >= 0) plan[pick]--; } rq--; reviews_today++; }",
              "void endDay() { undecided = AUTO ? 0 : rq; }"]
    # POLICY_VOR flag
    L.insert(1, f"const bool POLICY_VOR = {'true' if cfg.policy in ('vor', 'vorr') else 'false'};")
    return "\n".join(L)


def _loc(i, name, x, y, extra=""):
    return f'<location id="id{i}" x="{x}" y="{y}"><name x="{x - 20}" y="{y - 30}">{name}</name>{extra}</location>'


def router(name, route_call, smc):
    inv = '<label kind="invariant" x="0" y="0">t &lt;= DL</label>'
    loc = [_loc(0, "NewDay", 0, 0, "<committed/>"), _loc(1, "InDay", 150, 0, inv), _loc(2, "EOD", 300, 0, "<committed/>")]
    if smc: loc.append(_loc(3, "Finished", 450, 0))
    tr = [f'<transition><source ref="id0"/><target ref="id1"/><label kind="select">i : int[0,DAYS-1]</label>'
          f'<label kind="synchronisation">go!</label><label kind="assignment">startDay(i), {route_call}, t = 0</label></transition>',
          '<transition><source ref="id1"/><target ref="id2"/><label kind="guard">t == DL</label><label kind="synchronisation">eod!</label><label kind="assignment">endDay()</label></transition>']
    if smc:
        tr.append('<transition><source ref="id2"/><target ref="id0"/><label kind="guard">day &lt; RUNDAYS</label></transition>')
        tr.append('<transition><source ref="id2"/><target ref="id3"/><label kind="guard">day &gt;= RUNDAYS</label></transition>')
    else:
        tr.append('<transition><source ref="id2"/><target ref="id0"/></transition>')
    return f'<template><name>{name}</name>\n' + "\n".join(loc) + '\n<init ref="id0"/>\n' + "\n".join(tr) + "\n</template>"


def reviewer_template():
    return ('<template><name>Reviewer</name>\n'
            + _loc(0, "Idle", 0, 0) + "\n" + _loc(1, "Next", 100, 0, "<committed/>") + "\n"
            + _loc(2, "Busy", 200, 0, '<label kind="invariant" x="200" y="20">w &lt;= RT</label>') + "\n"
            '<init ref="id0"/>\n'
            '<transition><source ref="id0"/><target ref="id1"/><label kind="synchronisation">go?</label></transition>\n'
            '<transition><source ref="id1"/><target ref="id2"/><label kind="guard">rq &gt; 0 &amp;&amp; t &lt;= DL - RT</label><label kind="assignment">w = 0</label></transition>\n'
            '<transition><source ref="id1"/><target ref="id0"/><label kind="guard">rq == 0 || t &gt; DL - RT</label></transition>\n'
            '<transition><source ref="id2"/><target ref="id1"/><label kind="guard">w == RT</label><label kind="assignment">reviewStep()</label></transition>\n'
            '<transition><source ref="id2"/><target ref="id0"/><label kind="synchronisation">eod?</label></transition>\n'
            '<transition><source ref="id0"/><target ref="id0"/><label kind="synchronisation">eod?</label></transition>\n</template>')


def build(ver, cfg, smc=True):
    P = params(ver, cfg)
    decl = declarations(P, cfg, smc) + "\nbroadcast chan go;\nbroadcast chan eod;"
    sysline = {"fixed": "Router_fixed", "icies": "Router_icies", "vor": "Router_vor", "vorr": "Router_vor"}[cfg.policy]
    xml = ["<?xml version='1.0' encoding='utf-8'?>",
           "<!DOCTYPE nta PUBLIC '-//Uppaal Team//DTD Flat System 1.1//EN' 'http://www.it.uu.se/research/group/darts/uppaal/flat-1_2.dtd'>",
           "<nta>", "<declaration>" + escape(decl) + "</declaration>",
           router("Router_fixed", "routeFIFO()", smc), router("Router_icies", "routeFIFO()", smc), router("Router_vor", "routeVOR()", smc),
           reviewer_template(),
           f"<system>R = {sysline}();\nRev = Reviewer();\nsystem R, Rev;</system>", "</nta>"]
    return "\n".join(xml) + "\n", P


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=str(Path(__file__).resolve().parents[1] / "results" / "verification_inputs.json"))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--model", default="lgbm_balanced"); ap.add_argument("--fs", default="A")
    ap.add_argument("--policy", default="vor", choices=list(POLICY_KEYS)); ap.add_argument("--load", type=float, default=1.5)
    ap.add_argument("--reviewer", default="ref", choices=list(REVIEWERS)); ap.add_argument("--mode", default="auto", choices=["auto", "unreviewed"])
    a = ap.parse_args(argv)
    ver = json.loads(Path(a.json).read_text()); cfg = Config(a.model, a.fs, a.policy, a.load, a.reviewer, a.mode)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "model.xml").write_text(build(ver, cfg, True)[0]); (out / "model_symbolic.xml").write_text(build(ver, cfg, False)[0])
    print("wrote", out / "model.xml", "and model_symbolic.xml for", cfg.tag())


if __name__ == "__main__":
    main()
