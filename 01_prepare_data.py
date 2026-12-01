"""
Step 1 - Build a manageable subset of Amazon Reviews 2023 (Beauty_and_Personal_Care).

Inputs (put next to this script; plain .jsonl or compressed .jsonl.gz both work,
the script uses whichever it finds):
    Beauty_and_Personal_Care.jsonl[.gz]        <- REVIEW file (user ratings)
    meta_Beauty_and_Personal_Care.jsonl[.gz]   <- META file   (product content)

Outputs:
    interactions.csv        user_id, parent_asin, rating, timestamp
    items.csv               parent_asin, title, main_category, store, text
    preprocessing_stats.json  every count needed for the report's dataset /
                              preprocessing sections (duplicates, missing values, ...)

Why a subset? The full category has ~24M ratings and ~1M items. We keep a
deterministic random sample of USERS (all of their reviews), then apply a
k-core filter so every user/item has enough interactions to evaluate on.
"""
import gzip
import json
import os
import zlib

import pandas as pd

# ----------------------------- settings -------------------------------------
REVIEW_FILE = "Beauty_and_Personal_Care.jsonl"
META_FILE = "meta_Beauty_and_Personal_Care.jsonl"

USER_SAMPLE_PERCENT = 5      # keep ~5% of users (hash based, reproducible)
MIN_INTERACTIONS = 5         # k-core: min reviews per user AND per item
MAX_USERS = 5000             # cap the number of users after filtering
MAX_LINES = None             # e.g. 500_000 for a quick test run, None = all
SEED = 42
# -----------------------------------------------------------------------------

STATS = {}                   # collected for the report, saved at the end


def resolve(path):
    """Return `path` if it exists, otherwise `path + '.gz'`."""
    for candidate in (path, path + ".gz"):
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(f"Neither {path} nor {path}.gz found in this folder.")


def open_any(path):
    """Open plain or gzip-compressed text files."""
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def keep_user(user_id):
    """Deterministic sampling: same user is always kept or always dropped."""
    return zlib.crc32(user_id.encode("utf-8")) % 100 < USER_SAMPLE_PERCENT


def load_reviews():
    rows = []
    n_lines = 0
    with open_any(resolve(REVIEW_FILE)) as fp:
        for i, line in enumerate(fp):
            if MAX_LINES and i >= MAX_LINES:
                break
            n_lines = i + 1
            if i % 1_000_000 == 0:
                print(f"  reviews read: {i:,}")
            r = json.loads(line)
            uid = r.get("user_id")
            if not uid or not keep_user(uid):
                continue
            rows.append((
                uid,
                r.get("parent_asin"),
                r.get("rating"),
                r.get("timestamp") or r.get("sort_timestamp"),
            ))
    df = pd.DataFrame(rows, columns=["user_id", "parent_asin", "rating", "timestamp"])
    STATS["raw_review_lines_read"] = n_lines
    STATS["sampled_interactions"] = len(df)
    print(f"Sampled interactions: {len(df):,}")
    return df


def k_core(df, k):
    """Repeat until every user and every item has at least k interactions."""
    while True:
        before = len(df)
        df = df[df.groupby("user_id")["parent_asin"].transform("size") >= k]
        df = df[df.groupby("parent_asin")["user_id"].transform("size") >= k]
        if len(df) == before:
            return df


def to_text(value):
    """meta fields can be str, list or None -> always return one string."""
    if value is None:
        return ""
    if isinstance(value, list):
        return " ".join(str(v) for v in value)
    return str(value)


def load_meta(item_ids):
    items = {}
    empty = {"title": 0, "main_category": 0, "store": 0, "features": 0,
             "description": 0, "categories": 0}
    with open_any(resolve(META_FILE)) as fp:
        for i, line in enumerate(fp):
            if i % 200_000 == 0:
                print(f"  meta read: {i:,}")
            m = json.loads(line)
            pid = m.get("parent_asin")
            if pid not in item_ids:
                continue
            fields = {k: to_text(m.get(k)) for k in empty}
            for k, v in fields.items():
                if not v.strip():
                    empty[k] += 1
            items[pid] = {
                "parent_asin": pid,
                "title": fields["title"],
                "main_category": fields["main_category"],
                "store": fields["store"],
                "text": " ".join([fields["title"], fields["features"], fields["description"],
                                  fields["categories"], fields["store"]]),
            }
    STATS["empty_fields_among_candidate_items"] = empty
    return pd.DataFrame(items.values())


def main():
    print("1) Reading reviews ...")
    df = load_reviews()

    print("2) Cleaning, removing duplicates and applying k-core ...")
    n0 = len(df)
    df = df.dropna(subset=["user_id", "parent_asin", "rating"])
    STATS["rows_dropped_missing_id_or_rating"] = n0 - len(df)

    n1 = len(df)
    df = df.sort_values("timestamp").drop_duplicates(
        ["user_id", "parent_asin"], keep="last")
    STATS["duplicate_user_item_rows_removed"] = n1 - len(df)

    STATS["before_kcore"] = {"rows": len(df), "users": int(df.user_id.nunique()),
                             "items": int(df.parent_asin.nunique())}
    df = k_core(df, MIN_INTERACTIONS)
    STATS["after_kcore"] = {"rows": len(df), "users": int(df.user_id.nunique()),
                            "items": int(df.parent_asin.nunique())}
    print(f"  after k-core: {len(df):,} rows, {df.user_id.nunique():,} users, "
          f"{df.parent_asin.nunique():,} items")

    if df.user_id.nunique() > MAX_USERS:
        users = pd.Series(df.user_id.unique()).sample(MAX_USERS, random_state=SEED)
        df = df[df.user_id.isin(set(users))]

    print("3) Reading item metadata ...")
    items = load_meta(set(df.parent_asin))

    # Some items have no metadata (or only empty text) -> drop them (report this!)
    n_items_before_meta = df.parent_asin.nunique()
    items = items[items.text.str.strip() != ""]
    df = df[df.parent_asin.isin(set(items.parent_asin))]
    items = items[items.parent_asin.isin(set(df.parent_asin))]
    dropped = n_items_before_meta - df.parent_asin.nunique()
    STATS["items_dropped_no_metadata_or_empty_text"] = int(dropped)
    print(f"  items without usable metadata dropped: {dropped:,}")

    # Empty fields among the FINAL items (these go into the report's missing-value table)
    STATS["empty_fields_final_items"] = {
        col: int((items[col].astype(str).str.strip() == "").sum())
        for col in ["title", "main_category", "store", "text"]
    }

    df.to_csv("interactions.csv", index=False)
    items.to_csv("items.csv", index=False)

    n_users, n_items = df.user_id.nunique(), df.parent_asin.nunique()
    STATS["final"] = {
        "users": int(n_users), "items": int(n_items), "interactions": len(df),
        "rating_mean": round(float(df.rating.mean()), 4),
        "share_rating_ge_4": round(float((df.rating >= 4).mean()), 4),
        "interactions_per_user_mean": round(len(df) / n_users, 2),
        "interactions_per_item_mean": round(len(df) / n_items, 2),
        "sparsity": round(1 - len(df) / (n_users * n_items), 6),
        "rating_counts": {str(int(k)): int(v)
                          for k, v in df.rating.round().value_counts().sort_index().items()},
    }
    STATS["settings"] = {"user_sample_percent": USER_SAMPLE_PERCENT,
                         "min_interactions_kcore": MIN_INTERACTIONS,
                         "max_users": MAX_USERS, "seed": SEED}
    with open("preprocessing_stats.json", "w", encoding="utf-8") as f:
        json.dump(STATS, f, indent=2)

    print("\nPREPROCESSING / DATASET SUMMARY (use in the report)")
    print(json.dumps(STATS, indent=2))
    print("\nSaved: interactions.csv, items.csv, preprocessing_stats.json")


if __name__ == "__main__":
    main()