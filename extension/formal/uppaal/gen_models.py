"""Generate the UPPAAL 5 models of the review-SLA timer (FR-03b) for T in {2,4,8} and three variants.
   spec_sla     : invariant x<=T on Pending, sla_timeout enabled at x==T   (proposed requirement)
   late_timeout : invariant x<=T+2, timeout at x==T+2                     (invariant too weak vs requirement T)
   no_timeout   : no invariant, no timer                                  (specification as written: reviewer may stay silent)
The REQUIREMENT is always the same: A[] (Review.Pending imply x <= T) and Review.Pending --> (Resolved or Escalated).
NOT executed in the generating sandbox (no UPPAAL there); run with formal/uppaal/run.sh on a machine with verifyta."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
HEAD = ("<?xml version='1.0' encoding='utf-8'?>\n<!DOCTYPE nta PUBLIC '-//Uppaal Team//DTD Flat System 1.1//EN' "
        "'http://www.it.uu.se/research/group/darts/uppaal/flat-1_2.dtd'>\n")
def model(T, variant):
    inv = {"spec_sla": "x &lt;= T", "late_timeout": "x &lt;= T + 2", "no_timeout": ""}[variant]
    guard = {"spec_sla": "x == T", "late_timeout": "x == T + 2", "no_timeout": None}[variant]
    pend_inv = f'<label kind="invariant" x="-60" y="-40">{inv}</label>' if inv else ""
    esc_edge = (f'<transition><source ref="id0"/><target ref="id2"/><label kind="guard" x="60" y="40">{guard}</label>'
                f'<label kind="comment" x="60" y="60">sla_timeout</label></transition>') if guard else ""
    return (HEAD + f"""<nta>
<declaration>// {variant}, requirement bound T = {T}
const int T = {T};
clock x;</declaration>
<template>
<name>Review</name>
<location id="id0" x="0" y="0"><name x="-20" y="10">Pending</name>{pend_inv}</location>
<location id="id1" x="150" y="-60"><name x="140" y="-90">Resolved</name></location>
<location id="id2" x="150" y="60"><name x="140" y="70">Escalated</name></location>
<init ref="id0"/>
<transition><source ref="id0"/><target ref="id1"/><label kind="comment" x="60" y="-40">review (approve/override/reject at any time, or never)</label></transition>
{esc_edge}
<transition><source ref="id1"/><target ref="id1"/></transition>
<transition><source ref="id2"/><target ref="id2"/></transition>
</template>
<system>Process = Review();
system Process;</system>
</nta>
""")
QUERIES = """//bounded response: a pending review never stays pending longer than T
A[] (Process.Pending imply x <= T)
//liveness: every pending review is eventually resolved or escalated (no reviewer fairness assumed)
Process.Pending --> (Process.Resolved or Process.Escalated)
//no time-lock / deadlock
A[] not deadlock
//sanity (non-vacuity): escalation is reachable only if the timer exists
E<> Process.Escalated
"""
if __name__ == "__main__":
    for T in (2, 4, 8):
        for v in ("spec_sla", "late_timeout", "no_timeout"):
            open(os.path.join(HERE, f"sla_{v}_T{T}.xml"), "w").write(model(T, v))
    open(os.path.join(HERE, "sla.q"), "w").write(QUERIES)
