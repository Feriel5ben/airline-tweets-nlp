# Airline tweets: complaint routing and complaint search

Group home assignment, Text Mining and NLP (ITLB365). 

**Business problem.** An airline receives thousands of tweets a day. Most are praise or small talk, a few are
complaints that need a human. We
(1) route each tweet automatically: *no complaint* or the *type of complaint* (late flight, luggage, customer service...)
(text classification)
(2) let a customer-care agent find similar past complaints (search engine).

Report (PDF, ~2500 words): `report/` and Moodle. The repository link goes in the report.

## Dataset

Kaggle: **Twitter US Airline Sentiment** (file `Tweets.csv`, 14,640 tweets about six US airlines, February 2015,
labelled by crowd workers: sentiment and, for negative tweets, the reason).

1. Open the dataset page on Kaggle and click **Download** (a zip of a few MB).
2. Unzip it and put **`Tweets.csv`** in the folder `data/raw/`. The file `database.sqlite` from the same zip is not used:
   you can leave it out. Nothing in `data/raw/` is committed to GitHub (`.gitignore`).



## Structure

```
src/data.py        loading, cleaning, label building, train/val/test split
src/evaluate.py    metrics, confusion matrix, shared results log
src/search.py      TF-IDF, embedding and hybrid engines, ranking metrics
src/llm.py         runs a small open LLM locally (prompting and judge)
src/queries.py     the 30 hand-written search queries
notebooks/         one notebook per step, run in numeric order
results/           tables written by the notebooks (committed)
tests/             pytest tests
```

## Who does what

| Notebook | Content | 
|---|---|---|
| `01_exploration_and_split` | exploration, cleaning, the single shared split |
| `02_baseline_tfidf` | TF-IDF + Naive Bayes / logistic regression, grid search on the validation set |
| `03_finetune_bert` | fine-tuned DistilBERT | 
| `04_prompting_llm` | zero-shot / few-shot LLM | 
| `05_search_engines` | TF-IDF, embedding, hybrid search | 
| `06_llm_judge` | LLM-judge evaluation of the 3 engines | 



Run order: 01 -> 02 -> 03 and 04 (independent) -> 05 -> 06. Notebooks 03 and 04 compare
themselves with the TF-IDF predictions saved by 02.

## Working rules

- Work on a branch (`feature/<topic>`), open a pull request, another member reviews and merges.
- Small commits with a clear message .
- The split is created once in notebook 01. 
- Notebooks must run top to bottom (`Kernel > Restart & Run All`) before being committed.
- Results are written to `results/` through `src.evaluate.log_result`.



## Setup

```bash
pip install -r requirements.txt
pytest
```

Everything runs on an ordinary laptop, **no GPU and no Colab needed**. Rough durations on a CPU (they depend on the machine):

| Notebook | Duration |
|---|---|
| 01, 02, 05 (embeddings of ~6,000 tweets) | seconds to a few minutes |
| 03 fine-tuning DistilBERT | 30 to 60 minutes |
| 04 prompting (320 tweets, two prompts) | 15 to 30 minutes |
| 06 LLM judge (a few hundred short prompts) | 5 to 15 minutes |

Notebooks 04 and 06 run a small open LLM **on your own computer**: no API key and no account. The model
(`Qwen/Qwen2.5-1.5B-Instruct`, set in `src/llm.py`, about 3 GB) is downloaded once from Hugging Face the first time.
If you have a GPU (or use Colab with a free T4) it is much faster, and you can raise `N_VAL` and `N_TEST` in notebook 04.
