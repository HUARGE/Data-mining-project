# Content-Based Recommendation System (Amazon Beauty & Personal Care)

Course project: a content-based filtering recommender that suggests 5 new products to a user
from the TF-IDF content of products the user previously rated highly, evaluated with
Precision@5, Recall@5 and MAP@5, and served through a Streamlit GUI. The IEEE-format
report is in `report/`.

## Method in short

1. **Data** - Amazon Reviews 2023, category *Beauty_and_Personal_Care* (reviews + item metadata).
2. **Preprocessing** - hash-based 5 % user sample, duplicate (user, item) removal, 5-core filter,
   then a random cap of 5,000 users (every user keeps >= 5 ratings; because of the cap some items
   end up with fewer than 5), text cleaning (lowercase, HTML/punctuation removal, English stop words).
3. **Split** - per user, oldest ~80 % of interactions for training, newest ~20 % for testing.
4. **Vectorization** - TF-IDF (unigrams + bigrams, fitted on training items only) over
   title + features + description + categories + store.
5. **Similarity** - cosine similarity between a user profile (rating-weighted mean of the
   vectors of items rated >= 4) and every item.
6. **Recommendation** - drop items the user already interacted with, return the top 5.
7. **Evaluation** - Precision@5, Recall@5, MAP@5 and catalogue coverage against a random and a
   most-popular baseline, a paired bootstrap test and an ablation study;
   an item is *relevant* if the user rated it >= 4 in the test set.

## Repository layout

| File | Purpose |
|---|---|
| `01_prepare_data.py` | Builds `interactions.csv`, `items.csv` and `preprocessing_stats.json` from the raw Amazon files |
| `recsys.py` | Shared model: split, TF-IDF, cosine similarity, recommendation, metrics (used by evaluation **and** the GUI) |
| `02_evaluate.py` | Trains the model, computes the metrics, writes `results.csv`, `ablation.csv`, `significance.csv` |
| `03_make_figures.py` | Creates the report figures in `figures/` (the GUI screenshot is taken from the running app) |
| `04_report_stats.py` | Computes every other number quoted in the report text, writes `report_stats.json` |
| `app.py` | Streamlit GUI (user ID -> top 5 recommendations) |
| `interactions.csv`, `items.csv` | Processed dataset (small, committed so the project runs without the raw files) |
| `results.csv`, `ablation.csv`, `significance.csv`, `report_stats.json`, `preprocessing_stats.json` | Numbers used in the report |
| `report/main.tex` | IEEE conference paper (LaTeX, `IEEEtran`); figures are read from `figures/` |

## Setup

```bash
git clone https://github.com/HUARGE/Data-mining-project.git
cd Data-mining-project
python -m pip install -r requirements.txt
```

## Run

The processed CSV files are already in the repository, so steps 2-5 work immediately.

```bash
# 1) OPTIONAL - rebuild the CSV files from the raw data (takes ~30 minutes)
python 01_prepare_data.py

# 2) Train + evaluate (prints the metric table, writes results.csv)
python 02_evaluate.py

# 3) Report figures (writes figures/*.png)
python 03_make_figures.py

# 4) Other statistics quoted in the report (writes report_stats.json)
python 04_report_stats.py

# 5) Start the GUI
streamlit run app.py
```

`http://localhost:8501/?user=<USER_ID>` opens the GUI with the recommendations for that user
already shown (used for the report screenshot).

### Report

Upload `report/main.tex` together with the `figures/` folder to Overleaf (or compile locally with
`pdflatex main.tex` inside `report/`).

### Raw data (only needed for step 1)

The raw files are large (about 2.75 GB for the reviews) and are **not** in the repository
(`.gitignore`). Download both files for the category from
<https://amazon-reviews-2023.github.io/> and put them next to `01_prepare_data.py`
(`.jsonl` or `.jsonl.gz`, both are detected automatically):

- `Beauty_and_Personal_Care.jsonl.gz` (reviews)
- `meta_Beauty_and_Personal_Care.jsonl.gz` (item metadata)

## Results

Final dataset: 5,000 users, 6,334 items, 38,223 interactions (sparsity 99.88 %).
Evaluated on 4,021 users that have at least one relevant test item.

| Model | Precision@5 | Recall@5 | MAP@5 | Coverage |
|---|---|---|---|---|
| Content-based (TF-IDF + cosine) | 0.0065 | 0.0260 | 0.0146 | 64.5 % |
| Popularity baseline | 0.0034 | 0.0126 | 0.0064 | 0.1 % |
| Random baseline | 0.0001 | 0.0004 | 0.0003 | 95.7 % |

Absolute values are low because every user has only one or two relevant test items among
about 6,300 candidate products (a perfect recommender would reach Precision@5 = 0.27).
The content-based model beats the popularity baseline by about 2.3x in MAP@5 (paired bootstrap
95 % CI of the difference: [0.0047, 0.0119]) and recommends far more of the catalogue.

Ablation (MAP@5): unigrams only 0.0147, unweighted profile 0.0148, raw term frequency 0.0117,
title only 0.0112 - the full product text and sub-linear TF matter, bigrams and rating weights do not.

## Dataset citation

Hou, Y., Li, J., He, Z., Yan, A., Chen, X., McAuley, J. *Bridging Language and Items for
Retrieval and Recommendation.* arXiv:2403.03952, 2024 (Amazon Reviews 2023).