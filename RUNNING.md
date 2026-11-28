# Running and reproducing the project

Start with [README.md](README.md) for the results and notebook guide. This document
contains setup instructions and the limits of reproducibility.

## 1. Obtain the data

The CSV is not included. Obtain the same 50,000-row IMDb review file through the
authorized course/data source and check its redistribution conditions. It must
contain `review` and `sentiment`, with `negative` and `positive` labels.

Place it relative to the repository root at:

```text
data/IMDB_dataset.csv
```

The source-file SHA-256 is in `results/metrics.json`. Another release or row order
may not reproduce the same split and scores.

The initial split contains 39,665 training and 9,917 test reviews after removing
418 exact-review duplicates. It uses `test_size=0.2` and seed 42. DistilBERT takes
a stratified 10% validation split from the initial training set: 35,698 fitting
reviews and 3,967 validation reviews. Test data is not used for tuning.

## 2. Run the baseline locally

Use Python 3.11. From the repository directory:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --user --name imdb-baseline --display-name "IMDb baseline"
code .
```

Open `01_baseline.ipynb`, select the `IMDb baseline` kernel and run top to bottom.
If the optional `code` command is unavailable, open the directory in VS Code or
another notebook editor. Keep the working directory at the repository root.

The setup cell downloads `punkt`, `stopwords` and `wordnet` if needed. Initial
resource downloads require internet. Importing `nlp_code.py` alone does not
download them.

Alternatively, after installation and data placement:

```bash
python -m nbconvert --to notebook --execute 01_baseline.ipynb --output baseline_executed.ipynb --output-dir outputs --ExecutePreprocessor.kernel_name=imdb-baseline --ExecutePreprocessor.timeout=1800
```

The final cell exports the unchanged initial split to:

```text
data/processed/train_distilbert.csv
data/processed/test_distilbert.csv
```

These contain review text. Keep them local; `.gitignore` excludes them.

## 3. Run DistilBERT on Colab

1. Upload `02_distilbert_colab.ipynb` and choose a CUDA GPU runtime.
2. Upload `requirements-colab.txt`. Where these recorded versions are available,
   install them in a setup cell:

   ```python
   %pip install -r /content/requirements-colab.txt
   ```

   Restart the runtime after installation if necessary. Do not also install the
   baseline `requirements.txt` into this environment.
3. Keep a compatible CUDA-enabled PyTorch provided by the runtime. The historical
   session printed Python 3.13.16, PyTorch 2.14.1+cu130 and Tesla T4. Runtime
   availability changes; this is a record, not a guarantee that the same clean
   environment can still be installed. Exact cross-version reproduction is not promised.
4. Upload the generated training and test CSVs through the Files panel to `/content`.
   No Drive mount or personal computer path is needed.
5. Run top to bottom. Three training runs use GPU quota; each historical run took
   approximately 11–12 minutes. Save needed files from `outputs/` before the
   temporary runtime is cleared.

The notebook checks for CUDA before training. Reading its saved outputs does not
need a GPU. Public pretrained model downloads need no token for this workflow,
although anonymous requests may be rate limited. Never commit access tokens.

### Historical warmup setting

The recorded experiments used `warmup_steps=0.1`, a version-sensitive setting
retained here to document that configuration. I do not interpret it as a validated
10% warmup ratio. A different scheduler would define a new experiment; the scores
recorded in this repository would not describe that modified configuration.

## 4. Test the helpers

After installing the baseline dependencies:

```bash
python -m nltk.downloader punkt stopwords wordnet
python -m unittest discover -s tests -v
```

These five synthetic tests need neither the IMDb CSV nor a Transformer download.
They exercise preprocessing, word counts, word frequencies, label encoding and
LIME output on a small fitted classifier. They are not full model evaluations.

## 5. Recorded results and validation scope

The saved metrics correspond to my original experiment runs. The Naïve Bayes test
confusion matrix is `[[4312, 627], [698, 4280]]`, and the explained review has a
positive probability of 0.0602. Exact evaluation values are in
`results/metrics.json`.

The five helper tests and a Naïve Bayes check on the saved preprocessed split
passed. These checks do not verify the complete raw-text pipeline or a new GPU
run in a different environment. Full reproduction requires running the baseline
and Transformer notebooks with the data and environments described above.
