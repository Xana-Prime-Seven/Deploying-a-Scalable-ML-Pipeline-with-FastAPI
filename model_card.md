# Model Card

This card follows the supplied project template and documents the Census income classifier produced by `train_model.py`.

## Model Details

This is a binary classification model trained with scikit-learn's histogram-based gradient boosting classifier (HistGradientBoostingClassifier). It predicts whether an individual's recorded annual income belongs to the `>50K` or `<=50K` category. The model uses a maximum of 150 boosting iterations, a learning rate of 0.1, a maximum of 31 leaves per tree, a minimum of 20 samples per leaf, and a random seed of 42. The trained model, fitted one-hot encoder, and fitted label binarizer are saved as `model/model.pkl`, `model/encoder.pkl`, and `model/lb.pkl`, respectively.

## Intended Use

The model is intended as an educational demonstration of a reproducible machine learning pipeline, categorical subgroup evaluation, and a FastAPI inference endpoint. It can classify records matching the supplied Census dataset schema. It is not intended for decisions about employment, lending, housing, insurance, public benefits, or other consequential decisions affecting individuals.

## Training Data

The training source is the supplied `data/census.csv`, a copy of the historical Adult Census income dataset. It contains 32,561 records with 14 input features and the binary salary label. Twenty-four exact duplicate rows were removed before splitting to reduce the risk of identical records appearing in both partitions. The remaining 32,537 records were divided using a stratified 80/20 split with random state 42.

The training partition contains 26,029 records, including 6,271 records in the positive `>50K` class. Eight categorical features (workclass, education, marital status, occupation, relationship, race, sex, and native country) were one-hot encoded using the training partition only. Six numerical features were kept in their original units because the tree-based classifier does not require scaling. The original `?` values were preserved as explicit unknown categories rather than silently discarding affected records. The binary label was encoded as 0 for `<=50K` and 1 for `>50K`. The resulting training matrix has 108 input columns.

## Evaluation Data

The independent held-out test partition contains 6,508 records, including 1,568 positive and 4,940 negative labels. This partition was not used to fit the model, encoder, or label binarizer. The training-fitted transformations were reused unchanged. Evaluation uses unweighted individual records; the census sampling weight (`fnlgt`) is retained as a predictor, consistent with the supplied input schema.

In addition to overall evaluation, the pipeline computes precision, recall, and F1 for every distinct value of each of the eight categorical features. The resulting `slice_output.txt` includes 102 category entries, of which 101 had test observations. Holand-Netherlands had no test observations, so its evaluation is explicitly marked N/A instead of inventing an estimate.

## Metrics

The positive class is `>50K`. Precision is the proportion of predicted positive records that are actually positive. Recall is the proportion of actual positive records the model identifies. F1 is the harmonic mean of precision and recall, and accuracy is the proportion of all correctly classified records.

| Held-out metric | Value |
| --- | ---: |
| Precision | 0.7872 |
| Recall | 0.6652 |
| F1 score | 0.7211 |
| Accuracy | 0.8760 |

The confusion matrix contains 4,658 true negatives, 282 false positives, 525 false negatives, and 1,043 true positives. The positive-class recall indicates that approximately one-third of higher-income records were missed. The direct numerical output is stored in `metrics.json`, and undefined scores for nonempty slices are recorded as zero using scikit-learn's zero-division setting.

## Ethical Considerations

The data represent a historical population and incorporate structural inequalities that may not reflect current opportunities or conditions. Features such as race, sex, native country, marital status, and relationship can reflect or proxy protected characteristics. The model uses these features because they are included in the starter schema; doing so does not establish that their use is fair, lawful, or appropriate in a real-world application.

The slice results show that recall for the female subgroup is 0.5827 compared with 0.6811 for the male subgroup. Recall for the Black subgroup is 0.5632 compared with 0.6737 for the White subgroup. The Other race subgroup has only four positive observations, so its apparently perfect F1 score is not strong evidence of generalization. These differences are reasons for further analysis, not evidence of causation. The model's predicted labels should never be used to assess an individual's worth or eligibility.

## Caveats and Recommendations

The dataset, income threshold, and category definitions are historical; the model should not be interpreted as a current income estimator. Subgroups with few records or no positive examples yield unstable or undefined performance estimates. Unknown categories at inference are handled by the one-hot encoder without refitting, but predictions for unfamiliar combinations may be unreliable. The evaluation is a single stratified holdout, not external validation or a comprehensive fairness assessment.

Before any new research use, evaluate the model on more recent and representative data, report subgroup uncertainty and additional fairness metrics, and assess whether sensitive attributes and proxies should be removed. Monitor data drift and performance changes. For reproducibility, use the supplied dependency versions, and only load the trusted serialized artifacts from this project.
