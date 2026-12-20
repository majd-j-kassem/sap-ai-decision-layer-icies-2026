// symbolic queries, run on model_symbolic.xml (reference config: lgbm_balanced_A_vor_L1.5_ref_auto)
A[] reviews_today <= C
A[] R.EOD imply undecided == 0
A[] not deadlock
A[] overflow <= 0
A[] qlen <= B     // repeated for B = 0..103; the smallest B that holds is reported

// SMC queries, run on model.xml (N = runs per query)
E[<=5093; 200](max: value_off)
E[<=5093; 200](max: reviews_total)
E[<=5093; 200](max: harm_days)
E[<=5093; 200](max: lowacc_days)
E[<=5093; 200](max: norev_off)
E[<=5093; 200](max: late_caught)
E[<=5093; 200](max: unnecessary)
Pr[<=5093; 200](<> harm_days >= 1)
