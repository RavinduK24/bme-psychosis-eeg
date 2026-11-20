# Methods, logic, and the corrected result

## Who was included

Cohort 1 is OpenNeuro ds003944. The participant file has 82 people: 50 Psychosis and 32 Control. Quality control kept 65: 42 Psychosis and 23 Control. All 17 exclusions were for too many bad channels, which means more than 20% of the 50 modeled channels. One of those 17 is the second-wave recording sub-2177A. The included second-wave count is 9, and the first-wave count is 56.

Cohort 2 is OpenNeuro ds003947, 51 people after the same quality control (25 Psychosis, 26 Control). It was not scored for diagnosis.

Psychosis is coded 1 and Control is coded 0. The labels in the feature table match the official participant files. No person is in both cohorts.

## Preprocessing

The locked settings were: 60 Hz notch, resample to 250 Hz, features from 1–40 Hz, average reference, extended-Infomax ICA with ICLabel, and a crop of 2 seconds at each end. The remaining recording was cut into non-overlapping 5-second windows. A person needed at least 30 valid windows and at least half of the windows retained. Window rejection used amplitude, flatness, and RMS rules and did not use the diagnosis label. Every included person had between 47 and 75 valid windows.

Each person is one sample. Windows are averaged within the person before the classifier sees them.

## The Riemannian model

Six regions are used: frontal, frontocentral, central, temporal, parietal, and occipital. The electrode M2 has no region and is excluded from the regional signals. Within each 5-second window, the region signal is the mean of its electrodes, with its own mean removed, tapered with a Hann window, and transformed with a real FFT.

Four bands are used: delta 1–4 Hz, theta 4–8 Hz, alpha 8–13 Hz, and beta 13–30 Hz. A bin belongs to a band when its frequency is at least the low edge and below the high edge. The band covariance is the real part of the summed cross-spectrum, symmetrized, divided by its trace, and shrunk by `0.9 C + 0.1 I/6`. The person’s matrix is the log-Euclidean mean of that person’s window matrices. The tangent-space reference is the log-Euclidean mean of the training people only, recomputed in every fold. Held-out people do not enter the reference. The vector for each band is the matrix diagonal plus √2 times the upper off-diagonal entries. Four bands give 84 features. There is no PCA.

The classifier is logistic regression with C = 0.01, balanced class weights, the lbfgs solver, and a maximum of 1000 iterations. A standard scaler is fit on the training fold only. The cutoff is 0.5. The Cohort 1 score for each person is the mean of that person’s five out-of-fold probabilities. The split is 4 folds by 5 repeats, stratified by diagnosis and acquisition wave, seed 2026.

The pass rule was fixed beforehand. The 95% participant bootstrap interval for AUC must start above 0.50, and the full-pipeline label-permutation p-value must be at or below 0.025. The permutation shuffles diagnosis labels inside each acquisition wave and refits the whole cross-validation. The p-value is `(1 + count of null AUCs at least as large as the observed AUC) / 2001`. Only a pass would have allowed one diagnosis score on Cohort 2.

## The bug and the correction

The matrix logarithm and the matrix exponential originally shared a step that forced every eigenvalue to be at least `1e-12` before the transform. That floor is appropriate before a logarithm. It is wrong before an exponential, because log-eigenvalues of these covariances are negative. The floor replaced them with a tiny positive number, the exponential became 1, and every saved 6-by-6 person matrix was the identity.

The published AUC of 0.594 was computed from those identity matrices. It measured the wobble of an empty model, not an EEG difference. The dose check and the cohort-membership AUC of 0.478 from that run were empty for the same reason.

The correction keeps the positive floor only inside the logarithm. The exponential now receives the negative log-eigenvalues unchanged. A known diagonal matrix is restored by applying the exponential to its logarithm. After the fix, the 65 person matrices vary across people. Every other setting was left unchanged, and the recipe was rerun. The old permutation null was discarded so it could not be reused.

## Corrected Cohort 1 result

AUC 0.501, interval 0.345 to 0.661, permutation p 0.496, from 2000 permutations. The rule failed. At the cutoff 0.5 the counts are TN 11, FP 12, FN 16, TP 26, which is 37 of 65 correct. Cohort 2 EEG was not opened for a diagnosis score.

This sample can miss a real AUC of about 0.69, and clearing both parts of the rule would require a still higher value. The result does not prove that no EEG difference exists.

## Nine-feature model

Nine spectral features were fit with logistic regression at C = 0.1 and the same cutoff and cross-validation. This model never used the broken exponential. Cohort 1 AUC is 0.489 (interval 0.338 to 0.639), permutation p 0.529, and 30 of 65 were correct. It was not scored on Cohort 2, and a secondary model cannot reopen that test.

## Dose check

Among 41 Cohort 1 Psychosis participants with a numeric chlorpromazine-equivalent dose, 16 doses are zero and 25 are above zero. The 84 corrected Riemannian features were used to predict dose with a ridge model, alpha 10, inside the same style of repeated cross-validation. Spearman correlation between the out-of-fold prediction and the recorded dose is -0.225.

The p-value stored in `dose_check_result.json` is 0.809. That is the one-sided permutation p-value for a positive correlation: the proportion of shuffled-dose correlations at least as large as -0.225. It does not say the correlation is zero. A two-sided test of a Spearman value of -0.225 at 41 people is about 0.16. Either reading means the features do not provide a significant prediction of dose.

## Cohort-membership check

After the Cohort 1 decision was saved, Cohort 2 EEG was opened for one label-free check. The label was cohort membership, not diagnosis. The same Riemannian cross-validation was used. AUC is 0.666, with interval 0.568 to 0.764.

The interval starts above 0.50, so these covariance features detect a difference between the two recording groups. They do not detect Psychosis versus Control. No cohort indicator was added to the diagnosis model. Nine second-wave recordings are too few to support a ComBat correction, and a cohort label would be constant for almost all of Cohort 1. This check does not authorize a diagnosis score on Cohort 2.

## What was not changed

The window length, shrinkage, regions, bands, C, cutoff, and quality-control rule were not retuned after seeing the AUC. The 17 rejected recordings were not added back. No new classifier was trained.
