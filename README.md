# Authorship verification using selected artificial intelligence methods

Experiments and web application of the diploma thesis 'Authorship verification using selected artificial intelligence methods'.
Four families of methods decide whether two English texts were written by the same author - traditional BoW and TF-IDF representations, integrated syntactic graphs (ISG), transformer models and LLMs. The best traditional model is deployed as a web application.

The deployed website can be accessed through: [verifyauthor.dev](https://www.verifyauthor.dev)  
The diploma thesis (in Czech) is available at: <LINK_TO_BE_ADDED>  
The shared experiment code was later generalised into the Python package [avcore](https://pypi.org/project/avcore/) (GitHub repository is available at: https://github.com/Jpoker01/avcore).

## Results

The five best runs across all families on the PAN 2021 test set (19 999 pairs):

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **ModernBERT-large, classification head** | **95.99%** | **97.76%** | **94.14%** | **95.91%** |
| Longformer, classification head | 92.71% | 92.83% | 92.58% | **92.71%** |
| BigBird, classification head | 91.96% | 95.06% | 88.53% | **91.68%** |
| TF-IDF, absolute difference, logistic regression | 90.68% | 92.89% | 88.12% | **90.44%** |
| TF-IDF, absolute difference, LinearSVC | 90.08% | 93.69% | 85.96% | **89.66%** |

The tables of each family are in `experiments/results/tables` and all 52 runs are in `runs.csv` there (26 traditional, 13 graph, 9 transformer and 4 LLM).

## Tech Stack

- **Language:** Python 3.11 (experiments on 3.11.6, backend on 3.11.13), TypeScript
- **Data:** PAN 2020 large training set and PAN 2021 test set (fanfiction), cleaned with Beautiful Soup
- **Methods:**
  - **Traditional:** word BoW and TF-IDF
  - **Graph:** ISG vectors built with text2graphapi, spaCy (`en_core_web_sm`) and NLTK
  - **Transformers:** `answerdotai/ModernBERT-large`, `allenai/longformer-base-4096` and `google/bigbird-roberta-base` (PyTorch, Hugging Face transformers)
  - **LLMs:** `google/gemma-3-4b-it`, `Qwen/Qwen3-4B-Instruct-2507` and `ibm-granite/granite-4.0-h-small-FP8`, served by vLLM
- **Classifiers:** multinomial naive Bayes, logistic regression, LinearSVC, k-nearest neighbors, random forest (scikit-learn 1.3.2) and XGBoost
- **Hyperparameter tuning:** Optuna, 30 trials per study, one SQLite file per study
- **Tracking:** MLflow hosted on Databricks
- **Infrastructure:** Kubernetes Jobs, NVIDIA RTX PRO 6000 for the transformers and NVIDIA A40 for the LLMs
- **Web application:** FastAPI backend, React with Vite and Tailwind CSS frontend
- **Tooling:** uv, ruff, pytest, Vitest, ESLint, GitHub Actions

## How it works

Every experiment is one Jupyter notebook that imports the shared code from `experiments/src/avcore`:

1. **Data (`notebooks/dataset`)** - `dataset_preprocessing.ipynb` cleans the raw PAN pairs and splits a validation set off the training pairs (273 065 training, 2 500 validation and 19 999 test pairs). `dataset_analysis.ipynb` computes the dataset facts quoted in the thesis.
2. **Experiments (`notebooks/traditional`, `/graph`, `/transformer`, `/llm`)** - one notebook per method, selected by its parameters (representation, combination, classifier or model):
    * **Cosine similarity** - the two texts of a pair are compared by the cosine similarity of their vectors (BoW, TF-IDF, ISG or transformer embeddings), with the threshold selected on the validation pairs.
    * **Pairwise classification** - the two vectors are combined by their absolute difference or element-wise product, and one of the six classifiers decides.
    * **Classification head** - a transformer is fine-tuned on the training pairs.
    * **Prompt** - an LLM is asked whether the two texts have the same author (`prompts/prompt_llama2_v1.json`) and ONLY the "answer" value of its reply counts.
3. **Tuning** - the hyperparameters are tuned with Optuna on the validation pairs, and the test pairs are scored once by the final model. A killed run continues from its study and its checkpoint.
4. **Runs (`k8s`)** - each run is a Kubernetes Job that executes its notebook and refuses to start when the cleaned data differs from `dataset_preprocessing_facts.json`. Each family was launched from its own tag.
5. **Results (`results`)** - every run writes a folder with its params, metrics, test predictions and the context of the run (commit and package versions). `tools/upload_run.py` uploads the folders to MLflow and `tools/build_tables.py` builds the tables of the thesis from them.
6. **Web application (`webapp`)** - the backend serves the TF-IDF, absolute difference, logistic regression model (test F1 90.44%) and the frontend sends it two texts of 20 000 to 100 000 characters, typed in or read from a .txt, .docx or .pdf file.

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

The transformer and LLM notebooks need their own dependency group. The two groups need different torch builds, so they can NOT be installed into one environment:

```bash
uv sync --frozen --group transformer
uv sync --frozen --group llm
```

### Running tests

```bash
uv run --frozen ruff check
uv run --frozen pytest -m "not cerit"
```

Tests marked `cerit` need the transformer group, a GPU, the PAN data or downloaded resources and are left out by the command above.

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

Each run writes its result folder into the home directory. The upload to MLflow needs the Databricks credentials - copy `experiments/.env.example` to `experiments/.env` and fill them in.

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
