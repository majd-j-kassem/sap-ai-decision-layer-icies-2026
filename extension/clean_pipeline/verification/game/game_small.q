strategy safe = control: A[] qlen <= C
strategy opt = maxE (value_total) [<=2] {} -> {c, lvl}: <> done == 1 under safe
E[<=2; 100](max: value_total) under opt
E[<=2; 100](max: value_total) under safe
E[<=2; 100](max: norev_total)
E[<=2; 1000](max: qlen) under opt
Pr[<=2; 1000](<> qlen > C) under opt
saveStrategy("/tmp/claude-1000/s/135126448380/scratchpad/p4/opt_small.json", opt)
