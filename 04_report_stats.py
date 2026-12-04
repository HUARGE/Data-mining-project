"""
Step 4 - Compute the remaining numbers that are quoted in the report.

02_evaluate.py produces the metric tables; this script produces every other
statistic of the report text (dataset description, split, TF-IDF matrix,
evaluated users, hit counts, upper bounds, popularity baseline behaviour),
so that each number in the paper can be traced back to code.

Needs: interactions.csv, items.csv, preprocessing_stats.json and recsys.py
Run:   python 04_report_stats.py
Output: report_stats.json + a readable summary on the console
"""
import json

import numpy as np
import pandas as pd

import recsys

K = recsys.TOP_K


def missing_fields(items):
    """Table IV: empty metadata fields among the final items.

    title, main_category, store and the combined text are counted on items.csv
    as the model reads it (recsys.load_data turns missing values into ""); one
    store is literally "None" and is therefore counted as missing as well.
    features, description and categories are not stored in items.csv (they are
    merged into `text`), so their counts come from preprocessing_stats.json.
    """
    with open("preprocessing_stats.json", encoding="utf-8") as f:
        prep = json.load(f)["empty_fields_among_candidate_items"]
    counts = {col: int((items[col].astype(str).str.strip() == "").sum())
              for col in ["title", "main_category", "store"]}
    counts.update({col: int(prep[col]) for col in ["features", "description", "categories"]})
    counts["combined text"] = int((items.text.str.strip() == "").sum())
    return {col: {"empty_items": n, "share": round(n / len(items), 4)}
            for col, n in counts.items()}


def dataset_stats(inter, items):
    """Section II: final dataset (Table II) and missing values (Table IV)."""
    per_user = inter.groupby("user_id").size()
    per_item = inter.groupby("parent_asin").size()
    years = pd.to_datetime(inter.timestamp, unit="ms").dt.year
    n_items = len(items)
    return {
        "users": int(inter.user_id.nunique()),
        "items": int(n_items),
        "ratings": int(len(inter)),
        "ratings_per_user": {"mean": round(per_user.mean(), 2),
                             "median": float(per_user.median()),
                             "min": int(per_user.min()), "max": int(per_user.max())},
        "ratings_per_item": {"mean": round(per_item.mean(), 2), "min": int(per_item.min())},
        # The 5,000-user cap is applied after the 5-core filter (see 01_prepare_data.py),
        # so some items end up with fewer than 5 ratings.
        "items_with_fewer_than_5_ratings": int((per_item < 5).sum()),
        "share_items_fewer_than_5_ratings": round(float((per_item < 5).mean()), 4),
        "share_5_star": round(float((inter.rating == 5).mean()), 4),
        "share_rating_ge_4": round(float((inter.rating >= 4).mean()), 4),
        "years": [int(years.min()), int(years.max())],
        "mean_words_item_text": round(float(items.text.str.split().str.len().mean()), 1),
        "main_category_counts": {(k or "(empty)"): int(v) for k, v
                                 in items.main_category.value_counts().head(5).items()},
        "missing_fields": missing_fields(items),
    }


def split_and_model_stats(train, test, model):
    """Section III: train/test split and TF-IDF matrix."""
    train_items = set(train.parent_asin)
    return {
        "train_ratings": int(len(train)),
        "test_ratings": int(len(test)),
        "items_in_train": len(train_items),
        "items_only_in_test": len(set(test.parent_asin) - train_items),
        "tfidf_shape": list(model.tfidf.shape),
        "tfidf_mean_nonzeros_per_item": round(float(model.tfidf.getnnz(axis=1).mean()), 1),
        "users_without_positive_train_rating": int(len(model.seen) - len(model.liked)),
    }


def evaluation_stats(model, test):
    """Sections III-H, V and VI: evaluated users, hits, upper bounds, popularity."""
    relevant = (test[test.rating >= recsys.LIKE_THRESHOLD]
                .groupby("user_id")["parent_asin"].apply(set))
    evaluated = relevant[[u in model.liked for u in relevant.index]]
    n_rel = evaluated.map(len)

    def hits(recommender):
        counts = [sum(pid in evaluated[u] for pid, _ in recommender(u, K))
                  for u in evaluated.index]
        return {"total_hits": int(sum(counts)), "users_with_hit": int(sum(c > 0 for c in counts))}

    popular_lists = [tuple(pid for pid, _ in model.popular_ids(u, K)) for u in evaluated.index]
    popular_items = sorted({pid for lst in popular_lists for pid in lst})
    top5 = np.argsort(-model.popularity)[:K]

    return {
        "users_total": int(len(model.seen)),
        "users_with_relevant_test_item": int(len(relevant)),
        "users_without_relevant_test_item": int(len(model.seen) - len(relevant)),
        "users_with_relevant_test_item_but_no_profile": int(len(relevant) - len(evaluated)),
        "users_evaluated": int(len(evaluated)),
        "relevant_items_per_evaluated_user": round(float(n_rel.mean()), 2),
        # Best possible values: all relevant items ranked first.
        "upper_bound_precision_at_5": round(float(np.mean(np.minimum(n_rel, K) / K)), 4),
        "upper_bound_recall_at_5": round(float(np.mean(np.minimum(n_rel, K) / n_rel)), 4),
        "content_based": hits(model.recommend_ids),
        "popularity": hits(model.popular_ids),
        "popularity_distinct_items_recommended": len(popular_items),
        "most_popular_train_items": [
            {"title": model.items.title.iloc[i][:80], "train_ratings": int(model.popularity[i])}
            for i in top5
        ],
    }


def main():
    inter, items = recsys.load_data()
    train, test = recsys.split_by_user(inter)
    model = recsys.ContentRecommender(items, train)

    stats = {
        "dataset": dataset_stats(inter, items),
        "split_and_model": split_and_model_stats(train, test, model),
        "evaluation": evaluation_stats(model, test),
        # Table III of the report (sample product records)
        "sample_products": items[["parent_asin", "title", "main_category", "store"]]
        .sample(4, random_state=3).to_dict("records"),
    }
    with open("report_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print("\nSaved: report_stats.json")


if __name__ == "__main__":
    main()
