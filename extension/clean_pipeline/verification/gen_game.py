"""Task 10, Part C: the routing model as a stochastic priced timed game for UPPAAL (TIGA safety synthesis + Q-learning with maxE).
Controller: for every escalated order class and the current queue, `review` (send all orders of the class to the review queue) or `band` (band action).
Environment: the arrivals of the day (a day of the test period, drawn by the environment); reviewer accuracy acc(l) with l = backlog load = escalated orders / C.
Orders are abstracted to expected values (integer arithmetic, milli cost units) so the game is symbolic; outcomes of single reviews are expectations, as in the Python rule.
Hard constraint (safety): A[] qlen <= C (never more than C orders in the review queue; with the band action every other order is decided by the end of the day)."""
import json, sys
from pathlib import Path
from xml.sax.saxutils import escape
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import gen_model as G


GROUPS = [(0, 1), (2, 3), (4, 5), (6, 7)]                     # 8 order classes -> 4 (adjacent classes of the same band)
N_SCEN = 8                                                      # the environment picks one of 8 day types (quantiles of the daily number of escalated orders)


def reduce(P):
    """Reduced game parameters: 4 classes, 8 day scenarios (quantile days of the test period), one-day horizon."""
    import numpy as np
    cnt = np.array(P["CNT"]); tot = cnt.sum(1); order = np.argsort(tot, kind="stable"); days = [int(order[round(q * (len(order) - 1))]) for q in np.linspace(0, 1, N_SCEN)]
    w = cnt.mean(0); R = {"C": P["C"], "CI": P["CI"], "A0": P["A0"], "AMIN": P["AMIN"], "KK": P["KK"], "days": days, "groups": GROUPS}
    R["CNT"] = [[int(sum(cnt[d, i] for i in g)) for g in GROUPS] for d in days]
    R["GC"] = [P["GC"][g[0]] for g in GROUPS]; R["DEF"] = [P["DEF"][g[0]] for g in GROUPS]
    R["PM"] = [int(round(sum(P["PM"][i] * w[i] for i in g) / sum(w[i] for i in g))) for g in GROUPS]; R["NC"] = len(GROUPS)
    assert all(len({P["GC"][i] for i in g}) == 1 and len({P["DEF"][i] for i in g}) == 1 for g in GROUPS)
    return R


def build(ver, cfg, scenario=None):
    """scenario: fix the day type (0..7) instead of letting the environment draw it (per day type evaluation)."""
    P0 = G.params(ver, cfg); P = reduce(P0); NC, NS = P["NC"], len(P["days"])
    arr = lambda xs: "{" + ", ".join(str(x) for x in xs) + "}"
    decl = f"""// generated REDUCED game model (4 classes, {NS} day types, one-day horizon): {cfg.tag()}
typedef int[-2000000000, 2000000000] big;
const int NS = {NS}; const int NC = {NC}; const int C = {P['C']}; const int CI = {P['CI']};
const int A0 = {P['A0']}; const int AMIN = {P['AMIN']}; const int KK = {P['KK']};
const int GC[NC] = {arr(P['GC'])}; const int PM[NC] = {arr(P['PM'])}; const int DEF[NC] = {arr(P['DEF'])};
const int CNT[NS][NC] = {{{", ".join(arr(r) for r in P['CNT'])}}};
clock t;
int c = 0; int q = 0; int qlen = 0; int lvl = 0; int cnt = 0; int today = 0; int done = 0;
big acc = 1000; big val_day = 0; big value_total = 0; big norev_total = 0; big val_norev = 0;   // ordinary variables: `meta` variables are not kept between transitions
big accm(int qq) {{ big e = qq - C; big a; if (e <= 0) return A0; a = A0 - (2 * KK * e + C) / (2 * C); if (a < AMIN) return AMIN; return a; }}
big vdef(int k) {{ return DEF[k] * (PM[k] * GC[k] - (1000 - PM[k]) * CI); }}
big vrev(int k) {{ return (acc * PM[k] * GC[k] - (1000 - acc) * (1000 - PM[k]) * CI) / 1000; }}
void startDay(int i) {{ int k; today = i; q = 0; val_norev = 0; for (k = 0; k < NC; k++) {{ q += CNT[i][k]; val_norev += CNT[i][k] * vdef(k); }} acc = accm(q); val_day = val_norev; c = 0; qlen = 0; lvl = 0; cnt = CNT[i][0]; }}
void nextClass() {{ c++; if (c < NC) cnt = CNT[today][c]; else cnt = 0; }}
void reviewClass() {{ val_day += cnt * (vrev(c) - vdef(c)); qlen += cnt; lvl = (5 * qlen) / C; if (lvl > 5) lvl = 5; nextClass(); }}
void endDay() {{ value_total += val_day; norev_total += val_norev; done = 1; }}
"""
    loc = lambda i, n, x, extra="": f'<location id="id{i}" x="{x}" y="0"><name x="{x}" y="-30">{n}</name>{extra}</location>'
    tr = lambda a, b, lab, ctrl=True: f'<transition{"" if ctrl else " controllable=\"false\""}><source ref="id{a}"/><target ref="id{b}"/>{lab}</transition>'
    lb = lambda k, v: f'<label kind="{k}">{escape(v)}</label>'
    game = ("<template><name>Game</name>\n" + loc(0, "Start", 0, "<committed/>") + loc(1, "Decide", 150, "<committed/>") + loc(2, "EndDay", 300, '<label kind="invariant">t &lt;= 1</label>') + loc(3, "Done", 450, '<label kind="exponentialrate">1</label>') +
            '\n<init ref="id0"/>\n' +
            tr(0, 1, lb("select", "i : int[0,NS-1]" if scenario is None else f"i : int[{scenario},{scenario}]") + lb("assignment", "startDay(i)"), False) +
            tr(1, 1, lb("guard", "c < NC && cnt > 0") + lb("assignment", "reviewClass()")) +
            tr(1, 1, lb("guard", "c < NC") + lb("assignment", "nextClass()")) +
            tr(1, 2, lb("guard", "c >= NC") + lb("assignment", "endDay()")) +
            tr(2, 3, lb("guard", "t >= 1"), False) + "\n</template>")
    xml = ("<?xml version='1.0' encoding='utf-8'?>\n<!DOCTYPE nta PUBLIC '-//Uppaal Team//DTD Flat System 1.1//EN' 'http://www.it.uu.se/research/group/darts/uppaal/flat-1_2.dtd'>\n<nta>"
           f"<declaration>{escape(decl)}</declaration>\n{game}\n<system>G = Game();\nsystem G;</system>\n</nta>\n")
    return xml, P


def queries(P, strategy_file, runs=100):
    return ["strategy safe = control: A[] qlen <= C",
            "strategy opt = maxE (value_total) [<=2] {} -> {c, lvl}: <> done == 1 under safe",
            f"E[<=2; {runs}](max: value_total) under opt", f"E[<=2; {runs}](max: value_total) under safe", f"E[<=2; {runs}](max: norev_total)",
            f"E[<=2; 1000](max: qlen) under opt", f"Pr[<=2; 1000](<> qlen > C) under opt",
            f'saveStrategy("{strategy_file}", opt)']
