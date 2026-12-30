# Findings — credit card fraud detection

- Source: ULB/Worldline, two historical days, 284,807 transactions, 492 frauds (0.172%). Remove 1,081 exact repeated rows, including 19 fraud-labeled; retained 283,726 and 473 frauds.
- Training 170,235 (342 frauds), validation 56,745 (57), later test 56,746 (74; 0.1304%). Time ties held together. 29 predictors: 28 anonymized PCA values and Amount. Absolute Time excluded.
- Candidate validation AP: balanced histogram gradient boosting .772837, balanced logistic .772670, undersampled extra trees .745708, undersampled RF .735329, logistic .643336, undersampled logistic .560353, histogram gradient boosting .161041, prior .001004. The winning margin is very small. No significance claim. Model choice and F2 cutoff both use validation, untouched later test used afterward.
- Test AP .792874 vs prior .001304, AUC .980973 vs .5000. Conditional test row-bootstrap AP [.7119,.8679], AUC [.9658,.9913].
- Validation-selected cutoff: 66 alerts, 54 frauds detected, 12 genuine alerts, 20 missed frauds; precision 81.82%, recall 72.97%, F1 .7714, F2 .7459. Default .5: 150 alerts, 60 frauds detected, 90 genuine alerts, 14 misses; recall 81.08%, precision 40%. Majority baseline accuracy 99.8696%, but no frauds detected.
- Brier .001534 vs prior .001303, so improved ranking does not imply better probability quality. Raw scores not calibrated probabilities.
- 300 bootstrap replications assume exchangeable test rows conditional on the fixed model: unknown card dependence and unmeasured training selection uncertainty limit inference. Amount totals in report are source units, not avoided losses.
- Data lacks card IDs, exact release dates for labels, raw PCA feature identities and timing, and independent later cohorts. No prospective deployment claim or financial advice.

**Conclusion:** Strong retrospective benchmark ranking on a chronological held-out section of the same two-day dataset, with a documented precision/recall/workload tradeoff. Not sufficient for real payment decisions.
