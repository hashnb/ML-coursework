# Telco customer churn classification

## Problem and outcome

This project predicts recorded customer churn using KNN, logistic regression and random forest. It compares baseline and tuned configurations under a common evaluation protocol. KNN with 25 neighbours and uniform votes was selected using training cross-validation. On the reserved test it achieved accuracy 0.7842, churn F1 0.5824 and ROC-AUC 0.8272. Logistic regression achieved higher test F1, but the pre-test selection was retained. This preserves the distinction between selecting a model and assessing its generalisation.

The public implementation is https://github.com/hashnb/ML-coursework. Genuine incremental commits record data exploration, preprocessing, baseline comparison, tuning and final evaluation. The notebooks, dependency versions, aggregate results and frozen configuration support reproduction. The work demonstrates a classification pipeline, not a deployed retention service.

## Corpus preparation and exploration

The specified Kaggle Telco Customer Churn dataset credits IBM sample data [1]. Version 1 contains 7,043 customer records and 21 columns. Churn describes departure within the last month: Yes becomes positive class 1 and No becomes 0. There are 1,869 churners and 5,174 stayers. The original CSV is hash-checked before loading. Its retrieved license label is Data files copyright Original Authors; customer-level files are therefore kept local rather than redistributed.

CustomerID is excluded from predictors because it identifies a record rather than a transferable customer characteristic. The remaining 19 predictors comprise tenure, MonthlyCharges and TotalCharges as numeric fields, with 16 categorical fields covering demographics, account arrangements and subscribed services. SeniorCitizen remains categorical despite its 0/1 labels. Surrounding spaces are trimmed and numeric conversion rejects unexpected values. Valid No internet service and No phone service categories are preserved.

There are no duplicate rows or customer IDs. Forty repeated predictor profiles belong to distinct IDs and are retained. Eleven blank TotalCharges values occur at zero tenure; they remain missing because their actual values are unknown. Learned imputation is deferred to training folds.

An 80/20 stratified split with seed 42 reserves 1,409 customers for final evaluation and uses 5,634 for development. Training contains 1,495 churners, 4,139 stayers and eight missing totals. These proportions and the seed are project choices, not lecturer requirements. Detailed feature-to-target exploration uses training data only.

Figure 1 shows contract churn rates: month-to-month 42.75% across 3,102 customers, one year 11.08% across 1,173, and two years 2.87% across 1,359. Churners have median tenure 10 months versus 38 for stayers, and median monthly charges 79.95 versus 64.40 source units. Charge currency has not been verified. Tenure and TotalCharges correlate at approximately 0.829. These associations support retaining the predictors; they do not show that changing a contract or price causes a customer to stay.

<!-- figure:contract -->

Figure 1 Training churn rates by contract with customer counts

## Methodology and evaluation criteria

All models use complete scikit-learn pipelines. Numeric fields receive median imputation. KNN and logistic regression additionally standardise numeric values; random forest uses unscaled numeric values. Categorical fields are one-hot encoded, producing 46 numeric/encoded features in the development fits. Unknown validation categories receive zero indicators for that field. Imputers, scales and category vocabularies are learned only from each fit partition, following leakage-prevention guidance [2]. IDs and target values never enter the predictor matrix.

KNN classifies from nearby customers, so numeric units affect its distance calculation [3]. Its baseline uses five Euclidean neighbours and uniform voting. Logistic regression applies a logistic function to a regularised linear predictor [4]; the baseline uses L2 regularisation, C=1, lbfgs and 1,000 maximum iterations. Random forest combines decision trees [5]; its baseline uses 100 Gini trees, unrestricted depth, minimum leaf size 1, square-root feature sampling, bootstrap samples and seed 42. Full settings are saved in JSON.

Development uses the same five stratified folds, shuffled with seed 42, for every pipeline. A most-frequent-class reference predicts that all customers stay. Mean churn F1 is the primary selection metric because accuracy can conceal missed churners. F1 combines churn precision and recall; precision describes the reliability of churn alerts, while recall describes churner coverage [7]. Accuracy, ROC-AUC and average precision provide complementary views. ROC-AUC evaluates ranking across cutoffs. Average precision summarises precision-recall ranking and is not trapezoidal PR area. Undefined reference precision/F1 is recorded as zero.

Baseline versus tuned is the user's working interpretation of both experimental settings; lecturer clarification remains outstanding. Grid search evaluates complete pipelines [6]. KNN searches neighbours 5/15/25 with uniform/distance votes; logistic regression searches C=0.01/0.1/1/10; forest searches 100/200 trees, depth unrestricted/8 and leaf size 1/5. The original baselines are included: 18 candidates require 90 fold fits. No threshold search is performed. Exact score ties retain the first grid candidate, then the first model in KNN, logistic regression, forest order.

## Development comparison and frozen choice

Table 1 reports unweighted fold means and sample standard deviations. KNN improves F1 from 0.5463 to 0.6003, selecting 25 neighbours and uniform votes. Forest improves from 0.5385 to 0.5814, selecting 100 trees, depth 8 and leaf size 5. Logistic regression selects C=10, improving only from 0.5930 to 0.5965. Its gain is small relative to its tuned fold SD, 0.0328.

<!-- table:cv -->

Table 1 Development cross-validation churn F1

KNN's approximately 0.0038 lead over tuned logistic regression is smaller than either model's fold variation. The comparison does not establish statistical superiority. The highest-mean-F1 rule nevertheless selects KNN. All selected settings, the prediction method and source/split hashes were frozen before test evaluation. Search scores have selection optimism because the same folds chose the settings; they are not independent estimates of final performance. No final-test information expanded the grids or changed the choice.

## Final model evaluation and error analysis

The fixed pipelines were refitted on all training customers and evaluated on the 1,409 reserved customers, including 374 churners. Table 2 shows both configurations for each required model and the reference. The selected KNN correctly predicts 893 stayers and 212 churners, but makes 142 false alarms and misses 162 churners. It detects 56.68% of churners, leaving substantial missed-churn risk. Its test F1 is below its selection-CV mean.

<!-- table:test -->

Table 2 Reserved-test results using unchanged prediction rules

Both logistic configurations achieve F1 0.6040 and identical class predictions, although their probability rankings differ slightly. KNN detects three extra churners compared with logistic regression but generates 33 extra false alarms. Tuned forest has the highest test ROC-AUC, 0.8432, demonstrating that ranking and F1 answer different questions. Figure 2 compares tuned-model ROC curves. These results did not change the frozen KNN or its threshold. Actual contact, incentive and missed-churn costs are unavailable, so no monetary optimum is claimed.

<!-- figure:roc -->

Figure 2 Tuned-model ROC curves on the reserved test

An invented 19-feature customer demonstrates the fitted KNN pipeline. It predicts Churn with score 0.68, representing positive-neighbour votes. This is not a calibrated real-world probability. The example has no observed outcome and supplies no additional accuracy evidence.

## Ethics during development and after deployment

Implemented safeguards include excluding identifiers, preserving originals, publishing only aggregate customer results, restricting learned transformations to training partitions, and keeping test data outside selection. Once evaluation exists, the training search runner rejects further tuning. Sixteen tests and independent checks cover metric direction, fold isolation, frozen settings and output consistency. Both notebooks run from fresh kernels. No translation tool was used to produce this report.

The selected model's subgroup errors were reviewed descriptively. SeniorCitizen=1 recall is 69/98 (0.7041), with false-positive rate 40/124 (0.3226). SeniorCitizen=0 recall is 143/276 (0.5181), with false-positive rate 102/911 (0.1120). Recorded female recall is 104/193 (0.5389), versus male recall 108/181 (0.5967). These unequal error rates warrant investigation before real use. Different group composition and sample variation may contribute; the analysis neither isolates an attribute's causal effect nor certifies fairness. No test-driven fairness adjustment was made.

For any future deployment, proposed controls are consent-appropriate data collection, access restrictions, limited retention, human review of retention offers, and monitoring of performance, calibration, drift and subgroup errors. Customers should not be penalised solely by a churn score. Retraining would require newly collected evidence and a fresh evaluation design. These are proposals, not deployed controls or a legal compliance claim.

## Limitations and possible enhancements

The sample data do not establish representativeness for a real provider. A random split does not test future-time generalisation. One split, one CV seed and small grids limit conclusions about ranking stability. One-hot categorical distance may also limit KNN, and its neighbour-based prediction requires retaining training representations. The positive scores have not been calibrated. Intersectional fairness, causal retention effects and business intervention costs were not evaluated.

Future work could use representative longitudinal data, repeated or nested development validation, calibration on fresh development data and explicit business-cost studies. Any such work needs a new holdout because this test has been inspected. The present result supports an explainable experimental comparison and a reproducible demonstration; it does not establish readiness for operational retention decisions.

## AI assistance and production evidence

OpenAI Codex was used from 10 to 16 November 2026 for planning, code generation, debugging, experiment execution, analysis, report drafting and editing. Appendix B records selected prompts, dates and uses; it is not a complete transcript. The brief permits Full AI for Part 1 and requires production evidence to be retained [8]. Local checks establish the recorded computations, not the student's understanding. The student must review the work and be able to explain its decisions and limitations in the viva.

<!-- END MAIN -->

## References

[1] BlastChar (2018) Telco Customer Churn. Kaggle, version 1, credits IBM sample data. Dataset and metadata retrieved 10 November 2026. https://www.kaggle.com/datasets/blastchar/telco-customer-churn

[2] scikit-learn developers (n.d.) Common pitfalls and recommended practices. Version 1.9.1 documentation. Accessed 16 November 2026. https://scikit-learn.org/stable/common_pitfalls.html

[3] scikit-learn developers (n.d.) Nearest Neighbors. Version 1.9.1 documentation. Accessed 16 November 2026. https://scikit-learn.org/stable/modules/neighbors.html

[4] scikit-learn developers (n.d.) Linear Models, Logistic regression. Version 1.9.1 documentation. Accessed 16 November 2026. https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression

[5] scikit-learn developers (n.d.) Ensembles, Forests of randomized trees. Version 1.9.1 documentation. Accessed 16 November 2026. https://scikit-learn.org/stable/modules/ensemble.html#forest

[6] scikit-learn developers (n.d.) GridSearchCV. Version 1.9.1 documentation. Accessed 16 November 2026. https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html

[7] scikit-learn developers (n.d.) Metrics and scoring. Version 1.9.1 documentation. Accessed 16 November 2026. https://scikit-learn.org/stable/modules/model_evaluation.html

[8] Robert Gordon University (2026) CM2604 Machine Learning Coursework Specification 2026/2027. Supplied assessment brief, pp. 3-4 and 9-12.
