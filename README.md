# IMDb sentiment classification

**Comparing a traditional text classifier with a fine-tuned Transformer.**
In this course project, I compared TF-IDF + Multinomial Naïve Bayes with a
fine-tuned DistilBERT model to classify IMDb movie reviews as negative or positive.

On the same held-out test set, DistilBERT reached **91.32% accuracy**, compared
with **86.64%** for Naïve Bayes, with **35.02% fewer classification errors**.

## Project at a glance

| | |
| --- | --- |
| Task | Binary sentiment classification of English movie reviews |
| Data | 50,000 original reviews; 49,582 after exact-review deduplication |
| Models | TF-IDF + Multinomial Naïve Bayes; fine-tuned `distilbert-base-uncased` |
| Tools | Python, pandas, NLTK, scikit-learn, LIME, PyTorch, Hugging Face, Colab |
| Work completed | Text-processing helpers, exploratory analysis, evaluation, local explanation, Transformer fine-tuning and two tuning experiments |
| Status | Baseline and GPU experiments completed; recorded evaluation results and five tested helper functions included. |

## Results

All precision, recall and F1 values are **macro averages**. Both models are
evaluated on the same 9,917 test reviews.

| Model | Accuracy | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| TF-IDF + Naïve Bayes | 86.6391% | 86.6451% | 86.6417% | 86.6390% |
| Selected DistilBERT | 91.3179% | 91.3354% | 91.3140% | 91.3164% |

### Where the predictions improved

| Naïve Bayes | DistilBERT |
| --- | --- |
| ![Naïve Bayes confusion matrix](figures/naive_bayes_confusion.png) | ![DistilBERT confusion matrix](figures/distilbert_confusion.png) |

Rows are actual classes and columns are predicted classes, negative then positive.
Negative reviews predicted positive decrease from **627 to 478**; positive reviews
predicted negative decrease from **698 to 383**. Total errors fall from **1,325
to 861**. The larger reduction is in positive reviews incorrectly called negative.

### Understanding one prediction

![Local LIME word contributions](figures/lime_contributions.png)

The explained review is negative and is correctly classified, with a positive
probability of **6.02%**. In this local explanation of the positive-class score,
`incoherent`, `moronic`, `dreadful` and `horrible` contribute against that class.
Positive contributions do not overturn the prediction. These weights describe
one local approximation, not universal word meanings or causal effects.

### What tuning changed

| DistilBERT experiment | Learning rate | Weight decay | Best validation macro F1 |
| --- | ---: | ---: | ---: |
| Reference | 2e-5 | 0.01 | 0.9100067389 |
| Smaller learning rate | 1e-5 | 0.01 | 0.9082408999 |
| Stronger regularization | 2e-5 | 0.1 | 0.9100069905 |

I started each run from the base pretrained checkpoint with the same seed and two
epochs, changing only one hyperparameter at a time. Reducing the learning rate
did not improve validation F1. I selected the stronger-weight-decay run because
its validation F1 was numerically highest, but the difference from the reference
was negligible. My experiments showed a clear gain over Naïve Bayes on this test,
**not a meaningful gain from these two tuning changes**.

## My work and technical choices

- **Data preparation:** I checked missing values and removed 418 duplicate reviews
  before splitting, keeping the first occurrence.
- **Reusable helpers:** I completed preprocessing, review-length and word-frequency
  functions, integer label encoding, and the LIME explanation helper.
- **Exploration:** I examined sentiment balance, review lengths and frequent/rare
  words, rather than assuming that frequency alone predicts sentiment.
- **Baseline evaluation:** I fitted TF-IDF only on training data, trained Naïve Bayes,
  and interpreted its classification report and confusion matrix.
- **Transformer comparison:** I used the same initial train/test split, a separate
  stratified validation set, dynamic padding and a 512-token limit.
- **Controlled experiments:** I tested smaller learning-rate updates and stronger
  regularization separately, selecting checkpoints by validation macro F1.
- **Result checking:** I compared both types of error and retained experiments that
  did not improve performance instead of presenting only successful trials.

## Explore the implementation

| File | What to look for |
| --- | --- |
| [01_baseline.ipynb](01_baseline.ipynb) | Data checks → preprocessing → exploration → TF-IDF/Naïve Bayes → LIME → CSV export |
| [02_distilbert_colab.ipynb](02_distilbert_colab.ipynb) | Validation split → tokenization → reference run → two tuning trials → held-out evaluation |
| [nlp_code.py](nlp_code.py) | Five small text-processing and explanation helpers |
| [tests/test_nlp_code.py](tests/test_nlp_code.py) | Synthetic checks for the helpers |
| [results/metrics.json](results/metrics.json) | Exact recorded metrics, confusion matrices and source-data checksum |
| [RUNNING.md](RUNNING.md) | Data placement, separate environments, commands and reproduction caveats |

## Quick start

The two notebooks include saved aggregate outputs and figures, so readers can
explore the results without obtaining the dataset or training a model.

I used separate environments: Python 3.11 for the baseline and a CUDA GPU runtime
for DistilBERT. [RUNNING.md](RUNNING.md) documents the corresponding requirements,
data placement and commands, including the version-sensitive historical warmup
setting. Compatibility with arbitrary newer/older library versions is not assumed.

## Course context and limitations

I completed this project as part of **IFT3700/IFT6758 at Université de Montréal**.
The instructor provided the project framework, helper-function interfaces and
parts of the data split, baseline and LIME workflow. I built on that framework
using scikit-learn, NLTK, LIME and Hugging Face for the implementation and
experiments described above.

Both models receive preprocessed text, which can lose negation. DistilBERT
truncates long reviews and reserves some training data for validation, unlike
the baseline. Tuning uses one seed and a small search; no optimality or statistical
significance is claimed. Naïve Bayes remains simpler and cheaper to run.

The recorded metrics are available in [results/metrics.json](results/metrics.json).
Environment details and reproduction notes are in [RUNNING.md](RUNNING.md).

## References

- scikit-learn: TF-IDF vectorization and Multinomial Naïve Bayes.
- NLTK: English stopwords, tokenization and WordNet lemmatization.
- LIME: local text-classification explanations.
- Hugging Face Transformers: `distilbert-base-uncased` and Trainer.
