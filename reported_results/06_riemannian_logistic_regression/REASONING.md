# Why the corrected result stands

The first Riemannian AUC of 0.594 is withdrawn. The matrix exponential clipped negative log-eigenvalues, every person matrix became the identity, and the classifier received no EEG information. After that function was corrected, the same locked model was rerun without any other change.

The corrected Cohort 1 AUC is 0.501 (interval 0.345 to 0.661), and the label-permutation p-value is 0.496. The written rule needed the interval to start above 0.50 and p at or below 0.025. The rule failed, so Cohort 2 was not given a diagnosis score. At the cutoff 0.5 the model was right for 37 of 65 people, below the 42 of 65 from calling everyone Psychosis.

The nine-feature model never used the broken function. It remains near chance (AUC 0.489, p 0.529) and was not a reason to open Cohort 2.

The corrected features do separate the recording groups. With diagnosis ignored, cohort membership has AUC 0.666 (interval 0.568 to 0.764). That is a shift between cohorts, not a psychosis marker. The dose association is Spearman -0.225. The saved p-value of 0.809 is one-sided for a positive correlation; the two-sided p-value is about 0.16. Neither supports putting dose into the classifier.

A different window, a retuned penalty, or another architecture on these 65 people would be a new look after the result was known. The sample can miss a real AUC around 0.69. The finished claim is the corrected null: the locked model did not pass, the earlier 0.594 was a bug, and Cohort 2 stayed closed for diagnosis.
