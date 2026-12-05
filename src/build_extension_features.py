"""Build purchase-cycle and train-only co-purchase features for existing candidates."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as csv
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix


KEYS = ["user_id", "product_id"]
SPLITS = ("train", "val", "test")
CYCLE = ("mean_repurchase_gap_days", "days_since_last_purchase", "purchase_cycle_ratio")
CO_PURCHASE = ("latest_basket_max_jaccard",)
VARIANTS = {"purchase_cycle": CYCLE, "co_purchase": CO_PURCHASE}
MIN_CO_BASKETS = 3
MAX_NEIGHBORS = 50


def packed(users, products):
    return (users.astype(np.int64) << 32) | products


def vector(table, name):
    return table[name].to_numpy()


def read_csv(path, types):
    return csv.read_csv(path, convert_options=csv.ConvertOptions(include_columns=list(types), column_types=types))


def prepare_history(raw, processed):
    splits = pq.read_table(processed / "user_splits.parquet")
    split_users = vector(splits, "user_id")
    target_cutoff = np.zeros(int(split_users.max()) + 1, dtype=np.int32)
    target_cutoff[split_users] = vector(splits, "target_order_number")
    split_ids = np.full(len(target_cutoff), -1, dtype=np.int8)
    for index, split in enumerate(SPLITS):
        split_ids[split_users[pc.equal(splits["split"], split).to_numpy()]] = index

    orders = read_csv(raw / "orders.csv", {
        "order_id": pa.int32(), "user_id": pa.int32(), "eval_set": pa.string(),
        "order_number": pa.int32(), "days_since_prior_order": pa.float64(),
    })
    order_slots = int(pc.max(orders["order_id"]).as_py()) + 1
    prior = orders.filter(pc.equal(orders["eval_set"], "prior"))
    user_ids = vector(prior, "user_id")
    cutoff = target_cutoff[np.minimum(user_ids, len(target_cutoff) - 1)]
    eligible = (user_ids < len(target_cutoff)) & (vector(prior, "order_number") < cutoff)
    prior = prior.filter(eligible)
    seq = vector(prior, "order_number")
    users = vector(prior, "user_id")
    sort = np.lexsort((seq, users))
    users, seq = users[sort], seq[sort]
    order_ids = vector(prior, "order_id")[sort]
    gaps = vector(prior, "days_since_prior_order")[sort]
    if not np.array_equal(np.isnan(gaps), seq == 1) or (gaps[~np.isnan(gaps)] < 0).any():
        raise ValueError("Unexpected missing or negative prior-order interval.")
    _, orders_per_user = np.unique(users, return_counts=True)
    if not np.array_equal(orders_per_user, target_cutoff[split_users].take(np.argsort(split_users)) - 1):
        raise ValueError("Prior order sequence disagrees with the stored split.")
    cumulative = np.cumsum(np.nan_to_num(gaps, copy=False))
    starts = np.r_[0, np.cumsum(orders_per_user)[:-1]]
    days = (cumulative - np.repeat(cumulative[starts], orders_per_user)).astype(np.float32)
    latest = seq == target_cutoff[users] - 1
    latest_days = np.zeros(len(target_cutoff), dtype=np.float32)
    latest_days[users[latest]] = days[latest]
    order_index = np.full(order_slots, -1, dtype=np.int32)
    order_index[order_ids] = np.arange(len(order_ids), dtype=np.int32)

    items = read_csv(raw / "order_products__prior.csv", {"order_id": pa.int32(), "product_id": pa.int32()})
    index = order_index[vector(items, "order_id")]
    use = index >= 0
    return users, days, latest, latest_days, split_ids, index[use], vector(items, "product_id")[use]


def cycle_features(users, days, latest_days, order_index, products):
    history_keys = packed(users[order_index], products)
    sort = np.argsort(history_keys)
    history_keys = history_keys[sort]
    points = np.r_[0, np.flatnonzero(history_keys[1:] != history_keys[:-1]) + 1]
    sorted_days = days[order_index[sort]]
    counts = np.diff(points, append=len(history_keys))
    last = np.maximum.reduceat(sorted_days, points)
    first = np.minimum.reduceat(sorted_days, points)
    keys = history_keys[points]
    average = np.divide(last - first, counts - 1, out=np.full(len(points), np.nan, dtype=np.float32), where=counts > 1)
    elapsed = latest_days[keys >> 32] - last
    ratio = np.divide(elapsed, average, out=np.full_like(average, np.nan), where=average > 0)
    return keys, counts, (average, elapsed, ratio)


def train_neighbors(order_index, products, training_order):
    training_rows = training_order[order_index]
    n_products = int(products.max()) + 1
    basket_rows = np.cumsum(training_order, dtype=np.int32) - 1
    columns = products[training_rows]
    baskets = csr_matrix(
        (np.ones(len(columns), dtype=np.int32), (basket_rows[order_index[training_rows]], columns)),
        shape=(int(training_order.sum()), n_products),
    )
    if baskets.nnz != len(columns):
        raise ValueError("A product occurs more than once in a training basket.")
    inverted = baskets.T.tocsr()
    support = np.diff(inverted.indptr)
    neighbors = np.zeros((n_products, MAX_NEIGHBORS), dtype=np.int32)
    similarities = np.zeros(neighbors.shape, dtype=np.float32)
    for start in range(1, n_products, 512):
        counts = inverted[start:start + 512] @ baskets
        for row in range(counts.shape[0]):
            anchor = start + row
            offsets = slice(counts.indptr[row], counts.indptr[row + 1])
            ids, together = counts.indices[offsets], counts.data[offsets]
            valid = (ids != anchor) & (together >= MIN_CO_BASKETS)
            ids, together = ids[valid], together[valid]
            scores = together / (support[anchor] + support[ids] - together)
            best = np.lexsort((ids, -scores))[:MAX_NEIGHBORS]
            neighbors[anchor, :len(best)] = ids[best]
            similarities[anchor, :len(best)] = scores[best]
    return neighbors, similarities


def project_neighbors(keys, anchor_users, anchor_products, neighbors, similarities):
    result = np.zeros(len(keys), dtype=np.float32)
    for start in range(0, len(anchor_users), 30_000):
        block = slice(start, start + 30_000)
        ids = neighbors[anchor_products[block]]
        positive = ids != 0
        proposed = packed(anchor_users[block, None], ids)[positive]
        locations = np.searchsorted(keys, proposed)
        locations = np.minimum(locations, len(keys) - 1)
        exists = keys[locations] == proposed
        values = similarities[anchor_products[block]][positive]
        np.maximum.at(result, locations[exists], values[exists])
    return result


def build(project_root, output_dir):
    """Save key-aligned extension columns and feature generation timings."""
    start = perf_counter()
    raw, processed = project_root / "data" / "raw", project_root / "data" / "processed"
    feature_dir = output_dir / "features"
    feature_dir.mkdir(parents=True, exist_ok=True)
    users, days, latest, latest_days, split_ids, order_index, products = prepare_history(raw, processed)
    history_done = perf_counter()
    keys, counts, cycle = cycle_features(users, days, latest_days, order_index, products)
    cycle_done = perf_counter()
    print(f"Purchase-cycle features built for {len(keys):,} candidate pairs.", flush=True)
    training_order = split_ids[users] == 0
    neighbors, similarities = train_neighbors(order_index, products, training_order)
    anchor_mask = latest[order_index]
    co_purchase = project_neighbors(keys, users[order_index[anchor_mask]], products[anchor_mask], neighbors, similarities)
    co_done = perf_counter()
    print(f"Co-purchase scores built using {int(training_order.sum()):,} training history baskets.", flush=True)

    coverage = {}
    for index, split in enumerate(SPLITS):
        base = pq.read_table(processed / f"features_{split}.parquet", columns=KEYS + ["up_purchase_count"])
        user_ids, product_ids = (vector(base, name) for name in KEYS)
        split_keys = packed(user_ids, product_ids)
        positions = np.searchsorted(keys, split_keys)
        if (len(base) != len(np.unique(split_keys)) or
                len(base) != np.count_nonzero(split_ids[keys >> 32] == index) or
                (positions >= len(keys)).any() or not np.array_equal(keys[positions], split_keys) or
                not (split_ids[user_ids] == index).all() or
                not np.array_equal(counts[positions], vector(base, "up_purchase_count"))):
            raise ValueError(f"{split} candidate keys or purchase counts disagree with base features.")
        for variant, values in (("purchase_cycle", cycle), ("co_purchase", (co_purchase,))):
            columns = {name: base[name] for name in KEYS}
            columns.update({
                name: pa.array(values[column][positions], from_pandas=True)
                for column, name in enumerate(VARIANTS[variant])
            })
            pq.write_table(pa.table(columns), feature_dir / f"{variant}_{split}.parquet")
        coverage[split] = {
            "candidates": len(base),
            "cycle_mean_available": int(np.isfinite(cycle[0][positions]).sum()),
            "positive_co_purchase": int((co_purchase[positions] > 0).sum()),
        }
    summary = {
        "training_history_baskets": int(training_order.sum()),
        "eligible_history_items": len(products),
        "minimum_co_purchase_baskets": MIN_CO_BASKETS,
        "maximum_neighbors_per_product": MAX_NEIGHBORS,
        "features": VARIANTS,
        "coverage": coverage,
        "time_seconds": {
            "read_history": history_done - start,
            "purchase_cycle": cycle_done - history_done,
            "co_purchase": co_done - cycle_done,
            "validate_and_write": perf_counter() - co_done,
        },
    }
    (output_dir / "feature_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    build(args.project_root, args.output_dir or args.project_root / "data" / "feature_extensions")
