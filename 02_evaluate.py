"""
Step 2 - Train the content-based model and evaluate it.

Needs: interactions.csv and items.csv (created by 01_prepare_data.py) and recsys.py
Run:   python 02_evaluate.py
Output:
    results.csv    main table: content-based model vs. popularity and random baselines
    ablation.csv   effect of single design choices of the content-based model
    significance.csv  paired bootstrap 95% CI of the MAP@5 difference to each baseline
    (console)      both tables + a sample recommendation list
"""
import numpy as np
import pandas as pd

import recsys

K = 5
SEED = 42
N_BOOTSTRAP = 2000

# One change at a time with respect to the default configuration ("Full model").
ABLATIONS = {
    "Full model (default)": {},
    "Unigrams only": {"ngram_range": (1, 1)},
    "Unweighted profile": {"weighted": False},
    "Raw term frequency": {"sublinear_tf": False},
    "Title only": {"text_field": "title"},
}


def paired_bootstrap(ap_a, ap_b, rng, n=N_BOOTSTRAP):
    """Resample users with replacement; return mean difference and its 95% CI."""
    users = list(ap_a)
    diff = np.array([ap_a[u] - ap_b[u] for u in users])
    idx = rng.integers(0, len(diff), size=(n, len(diff)))
    means = diff[idx].mean(axis=1)
    return {"MAP difference": diff.mean(),
            "CI 2.5%": np.percentile(means, 2.5),
            "CI 97.5%": np.percentile(means, 97.5)}


def main():
    inter, items = recsys.load_data()
    train, test = recsys.split_by_user(inter)
    print(f"train interactions: {len(train):,} | test interactions: {len(test):,}")

    # ---- main model + baselines ----
    print("Building TF-IDF model ...")
    model = recsys.ContentRecommender(items, train)
    print(f"TF-IDF matrix: {model.tfidf.shape[0]:,} items x {model.tfidf.shape[1]:,} terms")

    print("Evaluating content-based model ...")
    content, ap_content = recsys.evaluate(model, test, k=K, per_user=True)

    print("Evaluating popularity baseline ...")
    popular, ap_popular = recsys.evaluate(model, test, k=K, recommender=model.popular_ids,
                                          per_user=True)

    print("Evaluating random baseline ...")
    rng = np.random.default_rng(SEED)
    baseline, ap_random = recsys.evaluate(
        model, test, k=K, recommender=lambda u, k: model.random_ids(u, k, rng), per_user=True
    )

    results = pd.DataFrame({
        "Content-based (TF-IDF + cosine)": content,
        "Popularity baseline": popular,
        "Random baseline": baseline,
    }).T
    print("\n", results.round(4).to_string())
    results.round(4).to_csv("results.csv")

    # ---- paired bootstrap: is the MAP@5 gain over a baseline larger than chance? ----
    sig = {}
    for name, ap_base in [("Popularity baseline", ap_popular), ("Random baseline", ap_random)]:
        sig[name] = paired_bootstrap(ap_content, ap_base, rng)
    sig = pd.DataFrame(sig).T
    print(f"\nPaired bootstrap of the MAP@{K} difference (content-based minus baseline):")
    print(sig.round(4).to_string())
    sig.round(4).to_csv("significance.csv")

    # ---- ablation study (analysis only; the default model is NOT re-selected) ----
    print("\nAblation study ...")
    rows = {}
    for name, kwargs in ABLATIONS.items():
        variant = model if not kwargs else recsys.ContentRecommender(items, train, **kwargs)
        rows[name] = recsys.evaluate(variant, test, k=K)
        print(f"  {name:<22} MAP@{K} = {rows[name][f'MAP@{K}']:.4f}")
    ablation = pd.DataFrame(rows).T.drop(columns="users_evaluated")
    print("\n", ablation.round(4).to_string())
    ablation.round(4).to_csv("ablation.csv")

    # Example output for a screenshot / sanity check
    sample_user = next(iter(model.liked))
    print(f"\nSample recommendations for user {sample_user}:")
    print(model.recommend(sample_user, K)[["rank", "title", "main_category", "similarity"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
