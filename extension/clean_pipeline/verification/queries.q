// symbolic queries, run on model_symbolic.xml (reference config: lgbm_balanced_A_vor_L1.5_ref_auto)
A[] reviews_today <= C
A[] R.EOD imply undecided == 0
A[] not deadlock
A[] overflow <= 0
A[] qlen <= B     // repeated for B = 0..50; the smallest B that holds is reported

// SMC queries, run on model.xml (N = runs per query)
E[<=8270; 200](max: value_total)
E[<=8270; 200](max: reviews_total)
E[<=8270; 200](max: harm_days)
E[<=8270; 200](max: lowacc_days)
E[<=8270; 200](max: norev_total)
E[<=8270; 200](max: late_caught)
E[<=8270; 200](max: unnecessary)
Pr[<=8270; 200](<> harm_days >= 1)
