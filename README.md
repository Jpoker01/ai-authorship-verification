# Authorship verification of text using selected artificial intelligence methods

Experiments and a web application that decide whether two English texts were written by the same author.
Four families of methods are compared on the PAN 2020 and PAN 2021 datasets - traditional BoW and TF-IDF representations, integrated syntactic graphs (ISG), transformer models and LLMs.

**Built as part of a diploma thesis Authorship verification of text using selected artificial intelligence methods at Mendel University in Brno**

The best traditional model is deployed as a web application at: [verifyauthor.dev](https://www.verifyauthor.dev)  
The shared experiment code is available as a PyPI package: [avcore](https://pypi.org/project/avcore/)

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

The fourth model (orange in the picture) is the one deployed in the web application.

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

The transformer models were trained on an NVIDIA RTX PRO 6000, the LLMs ran on an NVIDIA A40 and all other experiments ran on a CPU.

## How it works

<p align="center">

<img src="docs/assets/experiment_pipeline.png" alt="Pipeline from the PAN data to the web app" width="100%">
</p>

1. **Data** - the pairs are cleaned and a validation set is split off the PAN 2020 pairs (`experiments/notebooks/dataset`).
2. **Experiments** - every method has its own notebook (`experiments/notebooks`) and they all share the code in `experiments/src/avcore`.
3. **Tuning** - the hyperparameters are tuned on the validation pairs and the final model is evaluated on the test pairs only once.
4. **Runs** - every run is a Kubernetes Job (`experiments/k8s`) and has its own folder in `experiments/results/runs`.
5. **Results** - the scripts in `tools` build the result tables from the run folders and upload the runs to MLflow.
6. **Web application** - the best traditional model is served by the backend (`webapp/backend`) and used from the frontend (`webapp/frontend`).

## Quickstart guide

### Prerequisites
- [uv](https://docs.astral.sh/uv/) and Git
- Node.js 22 for the frontend
- An NVIDIA GPU for the transformer and LLM notebooks

### Setup

```bash
git clone https://github.com/Jpoker01/ai-authorship-verification.git
cd ai-authorship-verification/experiments
uv sync --frozen
```

The transformer and LLM notebooks need their own dependency group. The two groups need different torch builds, so they can NOT be installed into one environment - run only the command of the group you need:

```bash
uv sync --frozen --group transformer
uv sync --frozen --group llm
```

### Running tests

### Running backend application

Run from the backend folder:  
```bash
uv run --frozen ruff check
uv run --frozen pytest -m "not cerit"
```

Tests marked `cerit` need the transformer group, a GPU, the PAN data or downloaded resources and are left out by the command above. The web application has its own tests - `uv run --frozen pytest` in `webapp/backend` and `npm test` in `webapp/frontend`.

### Data preparation

**The PAN data is not included in this repository, as its access is restricted.**
Place the four raw files into `experiments/data/raw/`:

```txt
pan20-authorship-verification-training-large.jsonl
pan20-authorship-verification-training-large-truth.jsonl
pan21-authorship-verification-test.jsonl
pan21-authorship-verification-test-truth.jsonl
```

Then run `notebooks/dataset/dataset_preprocessing.ipynb`, which writes the cleaned pairs into `experiments/data/processed/`.

### Running the experiments

The runs of the thesis were started as Kubernetes Jobs from the manifests in `experiments/k8s`. A notebook can also be run directly - set its parameters (representation, combination, classifier or model) in the first code cell and run all cells.

Each run saves its results into ~/results_v2. The upload script tools/upload_run.py reads the Databricks credentials from ~/diploma_thesis/experiments/.env, so clone the repository into ~/diploma_thesis (or change the two paths at the top of the script). Then copy experiments/.env.example to experiments/.env and fill in the credentials.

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

The work can be broken into two main parts:
* **Experiments** - The notebooks, the shared code and the results of all experiments
* **Web application** - The web application where the chosen model verifies the authorship of two texts

### Experiments (`/experiments`)

 * **pyproject.toml**, **uv.lock** - Dependencies and their locked versions
 * **.env.example** - Template of the `.env` file with the Databricks credentials
 * **/src/avcore** - Shared code of the notebooks (data, features, graph, classifiers, tuning, evaluation, tracking, LLM prompting, transformer training, result tables)
 * **/tests** - pytest tests of every module
 * **/data** - Raw and cleaned pairs, Optuna studies and saved models - **not included in git**
 * **/notebooks** - Jupyter notebooks
   * **/dataset** - Preprocessing and analysis of the PAN data
   * **/traditional** - BoW and TF-IDF with cosine similarity and with the pairwise classifiers
   * **/graph** - ISG vector extraction, cosine similarity and the pairwise classifiers
   * **/transformer** - Classification heads of the three models and cosine similarity of their embeddings
   * **/llm** - Classification by prompting
 * **/prompts** - The prompt of the LLM runs and a chat template used by the tests
 * **/k8s** - Job manifests, their generators, `launch.sh` and the live view `watch_progress.py`
 * **/results** - Results of the experiments
   * **/runs** - One folder per run (52) with its params, metrics, predictions and run context
   * **/tables** - Result tables and figure data of the thesis as CSV files
   * **/dataset_analysis**, **/dataset_preprocessing** - Executed dataset notebooks and their facts files
   * **mlflow_export.csv** - Export of all 52 MLflow runs

### Tools (`/tools`)

 * **upload_run.py** - Uploads the finished run folders to MLflow
 * **build_tables.py** - Builds the result tables from the run folders

### Web application (`/webapp`)

* **/backend** - FastAPI application
  * **main.py** - Initialization of the FastAPI application
  * **/core** - Configuration and the prediction code
  * **/routers**, **/schemas** - The `/predict` endpoint and its request and response
  * **/models** - The served vectorizer and classifier with `model_info.json`
  * **/test** - pytest tests
* **/frontend** - React application
  * **/src/components** - Components of the page
  * **/src/services** - Backend calls and reading of the uploaded files
  * **/test-files** - Sample files for the upload tests

## License

[Unlicense](LICENSE)
