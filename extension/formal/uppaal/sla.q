//bounded response: a pending review never stays pending longer than T
A[] (Process.Pending imply x <= T)
//liveness: every pending review is eventually resolved or escalated (no reviewer fairness assumed)
Process.Pending --> (Process.Resolved or Process.Escalated)
//no time-lock / deadlock
A[] not deadlock
//sanity (non-vacuity): escalation is reachable only if the timer exists
E<> Process.Escalated
