# Why this result stands

The locked Riemannian model is the test that was chosen before seeing its accuracy. Cohort 1 AUC was 0.594, the interval was 0.444 to 0.742, and the label-permutation p-value was 0.169. The written rule needed the interval to start above 0.50 and p at or below 0.025. The rule failed, so Cohort 2 was not given a diagnosis score.

The interval is wide because the sample is 42 Psychosis and 23 Control participants. The permutation result says an AUC of about 0.69 would have been needed for p to reach 0.025. This sample can miss a real effect of about that size. The result does not prove that no EEG difference exists.

Accuracy at the cutoff 0.5 was 40 of 65. Predicting Psychosis for every person is right for 42 of 65, so the accuracy is below that simple rule. AUC is the result that the rule uses.

The nine-feature model was also near chance (AUC 0.489, p 0.529) and was never a reason to open Cohort 2. Among 41 Cohort 1 Psychosis participants with a numeric dose, the Riemannian features did not predict dose (Spearman -0.084, p 0.569). The same features did not separate the two cohorts when diagnosis was ignored (AUC 0.478, interval 0.372 to 0.588).

Changing the 5-second window cannot meet the rule. Each person already contributes one averaged value, so overlap or a new window length does not add participants. A 50% overlap could move the AUC by about 0.01, or about 0.02 at most. The target still needs about 0.06 to 0.10. A 10-second window would produce about 29 windows and fail the existing 30-window rule. Lowering that rule after seeing the AUC would change the study to chase a result.

Other models on the same 65 people would be extra looks after the result was known. They would not be a valid pass of this rule. More participants, in a new run locked before anyone sees its accuracy, is what could meet the original target. On this dataset the finished statement is an underpowered negative result: the locked model did not pass, and Cohort 2 stayed closed for diagnosis.
