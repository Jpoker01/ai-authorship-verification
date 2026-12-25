# Authorship verification of text using selected artificial intelligence methods

Experiments and a web application that decide whether two English texts were written by the same author.
Four families of methods are compared on the PAN 2020 and PAN 2021 datasets - traditional BoW and TF-IDF representations, integrated syntactic graphs (ISG), transformer models and LLMs.

**Built as part of the diploma thesis "Authorship verification of text using selected artificial intelligence methods" at Mendel University in Brno**

The best traditional model is deployed as a web application at: [verifyauthor.dev](https://www.verifyauthor.dev)  
A standalone version of the shared experiment code is available as a PyPI package: [avcore](https://pypi.org/project/avcore/)

<p align="center">
<img src="docs/assets/webapp_showcase.gif" alt="Comparing two texts on verifyauthor.dev" width="100%">
</p>

## Results

The five best runs across all four families on the 19,999 pairs of the PAN 2021 test set:

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **ModernBERT-large, classification head** | **95.99 %** | **97.76 %** | **94.14 %** | **95.91 %** |
| Longformer-base-4096, classification head | 92.71 % | 92.83 % | 92.58 % | 92.71 % |
| BigBird-RoBERTa-base, classification head | 91.96 % | 95.06 % | 88.53 % | 91.68 % |
| TF-IDF, absolute difference, logistic regression | 90.68 % | 92.89 % | 88.12 % | 90.44 % |
| TF-IDF, absolute difference, LinearSVC | 90.08 % | 93.69 % | 85.96 % | 89.66 % |

The 95 % confidence intervals of the F1 scores, computed on 10,000 bootstrap resamples of the test set:

<p align="center">
<img src="docs/assets/f1_confidence_intervals.png" alt="95 % confidence intervals of the F1 scores of the five best runs" width="100%">
</p>

The TF-IDF model with logistic regression (orange in the picture) is the one deployed in the web application.

All result tables are in the folder [`experiments/results/tables`](experiments/results/tables) - one for each family and `runs.csv` with all 52 runs.

## Tech Stack

- **Languages:** Python 3.11, TypeScript
- **Data:** PAN 2020 large training set and PAN 2021 test set
- **Methods:**
  - **Traditional:** word BoW and TF-IDF
  - **Graph:** ISG vectors built with text2graphapi, spaCy and NLTK  
  - **Transformers:** [ModernBERT-large](https://huggingface.co/answerdotai/ModernBERT-large), [Longformer-base-4096](https://huggingface.co/allenai/longformer-base-4096) and [BigBird-RoBERTa-base](https://huggingface.co/google/bigbird-roberta-base)
  - **LLMs:** [gemma-3-4b-it](https://huggingface.co/google/gemma-3-4b-it), [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) and [granite-4.0-h-small-FP8](https://huggingface.co/ibm-granite/granite-4.0-h-small-FP8)
- **Classifiers:** naive Bayes, logistic regression, LinearSVC, k-nearest neighbors, random forest, XGBoost
- **Tuning and tracking:** Optuna, MLflow on Databricks
- **Orchestration:** Kubernetes Jobs
- **Web application:** FastAPI, React, Vite, Tailwind CSS

The transformer models ran on an NVIDIA RTX PRO 6000, the LLMs on an NVIDIA A40 and all other experiments on a CPU.

## How it works

1. **Data** - the pairs are cleaned and a validation set is split off the PAN 2020 pairs (`experiments/notebooks/dataset`).
2. **Experiments** - every family has its own notebooks (`experiments/notebooks`) and they all share the code in `experiments/src/avcore`.
3. **Tuning** - the hyperparameters are tuned on the validation pairs and the final model is evaluated on the test pairs only once.
4. **Runs** - every run is a Kubernetes Job (`experiments/k8s`) and has its own folder in `experiments/results/runs`.
5. **Results** - the scripts in `tools` build the result tables from the run folders and upload the runs to MLflow.
6. **Web application** - the best traditional model is served by the backend (`webapp/backend`) and used from the frontend (`webapp/frontend`).

## Quickstart guide

### Setup

You need [uv](https://docs.astral.sh/uv/) for Python and Node.js 22 for the frontend.

```bash
git clone https://github.com/Jpoker01/ai-authorship-verification.git
cd ai-authorship-verification/experiments
uv sync --frozen
```

### Running tests

Each part of the project has its own tests, which are run from its folder:

- `experiments` - `uv run --frozen pytest -m "not cerit"`
- `webapp/backend` - `uv run --frozen pytest`
- `webapp/frontend` - `npm ci` and then `npm test`

The option `-m "not cerit"` leaves out the tests that need the transformer packages or downloaded resources.

### Data preparation

**The PAN data is not included in this repository.**
Download the PAN 2020 large training set and the PAN 2021 test set from [Zenodo](https://zenodo.org/records/5106099) and place the four raw files into `experiments/data/raw/`:

```txt
pan20-authorship-verification-training-large.jsonl
pan20-authorship-verification-training-large-truth.jsonl
pan21-authorship-verification-test.jsonl
pan21-authorship-verification-test-truth.jsonl
```

Then run the preprocessing from the `experiments` folder, which writes the cleaned pairs into `experiments/data/processed/`:

```bash
uv run --frozen papermill notebooks/dataset/dataset_preprocessing.ipynb outputs/dataset_preprocessing.ipynb --cwd notebooks/dataset -k python3
```

### Running the experiments

The runs of the thesis were started as Kubernetes Jobs from the manifests in `experiments/k8s`. Each group can also be run from the `experiments` folder. The commands below run one notebook of each group, the others are run in the same way.

- `-p` sets a parameter of the notebook. Do not edit the notebook itself, because it runs only when all changes are committed and pushed.
- `-p SMOKE True -p RUN_TAG trial` runs a short trial on a few pairs (not available for the LLM notebook).

#### Traditional (BoW and TF-IDF)

```bash
uv sync --frozen
uv run --frozen papermill notebooks/traditional/bow_tfidf_pairwise_classification.ipynb outputs/traditional.ipynb --cwd notebooks/traditional -k python3 -p REPRESENTATION tfidf -p COMBINATION absolute_difference -p CLASSIFIER logistic_regression
```

#### Graph (ISG)

The vectors have to be extracted first. In PowerShell, use `$env:PYTHONHASHSEED = "0"` instead of the `export` line.

```bash
uv sync --frozen
uv run --frozen python -m nltk.downloader punkt_tab wordnet
export PYTHONHASHSEED=0
uv run --frozen papermill notebooks/graph/isg_vector_extraction.ipynb outputs/isg_vectors.ipynb --cwd notebooks/graph -k python3
uv run --frozen papermill notebooks/graph/isg_pairwise_classification.ipynb outputs/isg.ipynb --cwd notebooks/graph -k python3 -p COMBINATION element-wise -p CLASSIFIER logistic_regression
```

#### Transformer (needs an NVIDIA GPU)

```bash
uv sync --frozen --group transformer
uv run --frozen papermill notebooks/transformer/ModernBERT-large_classification_head.ipynb outputs/transformer.ipynb --cwd notebooks/transformer -k python3
```

#### LLM (needs an NVIDIA GPU and Linux)

```bash
uv sync --frozen --group llm
uv run --frozen papermill notebooks/llm/llm_classification.ipynb outputs/llm.ipynb --cwd notebooks/llm -k python3 -p MODEL_ID Qwen/Qwen3-4B-Instruct-2507
```

### Results of the runs

Each run saves its results into `~/results_v2` (a trial into `~/results_v2_smoke`). To upload the runs from `~/results_v2` to MLflow, create the experiment `/Shared/JP_authorship_verification_dt_v2` in Databricks, copy `experiments/.env.example` to `experiments/.env`, fill in the Databricks credentials and run from the `experiments` folder:

```bash
uv run --frozen python ../tools/upload_run.py
```

### Running the backend application

Run from the `webapp/backend` folder:

```bash
uv sync --frozen
uv run uvicorn main:app --reload
```

### Running the frontend application

Run from the `webapp/frontend` folder:

```bash
npm ci
npm run dev
```

Navigate to `http://localhost:5173`. The frontend calls the backend on `http://localhost:8000`, which can be changed with `VITE_API_URL`.

## Project structure

### Experiments (`/experiments`)

* **/notebooks** - Jupyter notebooks
  * **/dataset** - Cleaning and analysis of the PAN data
  * **/traditional** - BoW and TF-IDF
  * **/graph** - ISG
  * **/transformer** - Classification heads and embeddings of the transformers
  * **/llm** - Prompting of the LLMs
  * **/analysis** - Influence of single words on the decisions of the deployed model
* **/src/avcore** - Code shared by the notebooks
* **/prompts** - The prompt of the LLM runs
* **/k8s** - Manifests of the Kubernetes Jobs
* **/data** - Raw and cleaned pairs, Optuna studies and saved models (**not included in git**)
* **/results** - Results of the experiments
  * **/runs** - One folder for each of the 52 runs
  * **/tables** - Result tables as CSV files
* **/tests** - Tests of the shared code

### Tools (`/tools`)

* **build_tables.py** - Builds the result tables from the run folders
* **bootstrap_f1.py** - Computes the confidence intervals of the F1 scores
* **upload_run.py** - Uploads the run folders to MLflow

### Web application (`/webapp`)

* **/backend** - FastAPI application with the deployed model
* **/frontend** - React application

## License

[Unlicense](LICENSE)
