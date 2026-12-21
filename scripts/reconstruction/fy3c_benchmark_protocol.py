"""Fixed FY benchmark data and masks shared by every model."""
from pathlib import Path

import numpy as np

from run_fy3c_saits_pilot import linear_interpolation

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = ROOT / "outputs/experiments"
EARLY_RUNS = ROOT / "archive/01_早期模型实验"
REFERENCE = EARLY_RUNS / "fy3c_saits_comparison/run_20261102_v1/prepared_data.npz"
PATCHES = EARLY_RUNS / "fy3c_spatiotemporal_pilot/run_20261111_v1/details/neighborhood_windows.npz"
OUTPUT = EXPERIMENTS / "fy3c_imputation_benchmark/run_20261201_v1"
YEARS = (2014, 2015, 2016, 2017)
DAYS, SIDE, CENTER = 31, 5, 12
SPLIT_SEED, TRAIN_SEED = 20261130, 20261026
SCENES = {
    "center_random20": (0, "center"),
    "center_gap7": (7, "center"),
    "center_gap14": (14, "center"),
    "patch_gap1": (1, "patch"),
    "patch_gap7": (7, "patch"),
    "patch_gap14": (14, "patch"),
    "stripe_gap7": (7, "stripe"),
}


def spatial_split(coords):
    blocks, reverse = np.unique(coords // 30, return_inverse=True, axis=0)
    rng = np.random.default_rng(SPLIT_SEED)
    selected = rng.choice(len(blocks), round(len(blocks) * .20), replace=False)
    held = np.isin(reverse, selected)
    near = (np.abs(coords[:, None] - coords[held]).max(axis=2) <= 4).any(axis=1)
    return ~near, held, near & ~held, blocks[selected]


def channels(area, vertical):
    if area == "center":
        return [CENTER]
    if area == "patch":
        return list(range(SIDE * SIDE))
    row, col = np.indices((SIDE, SIDE))
    return np.flatnonzero((col if vertical else row).ravel() == SIDE // 2)


def evaluation_remove(truth, random_mask, scene, vertical):
    length, area = SCENES[scene]
    remove = np.zeros(truth.shape, bool)
    if not length:
        remove[:, :, CENTER] = random_mask
    else:
        first = (DAYS - length) // 2
        for index in range(len(truth)):
            remove[index, first:first + length, channels(area, vertical[index])] = True
    return remove


def masked(truth, remove):
    score = np.isfinite(truth[:, :, CENTER]) & remove[:, :, CENTER]
    return np.where(remove, np.nan, truth), score


def training_remove(truth, rng, recipe):
    remove = np.zeros(truth.shape, bool)
    for index, window in enumerate(truth):
        observed = np.flatnonzero(np.isfinite(window[:, CENTER]))
        if not len(observed):
            continue
        mode = rng.choice(recipe["mask_modes"], p=recipe["mask_probabilities"])
        if mode == "center_random":
            count = min(max(1, round(.2 * len(observed))), max(1, len(observed) - 1))
            remove[index, rng.choice(observed, count, replace=False), CENTER] = True
        else:
            length = int(rng.choice(recipe["gap_lengths"], p=recipe["gap_probabilities"]))
            start = np.clip(rng.choice(observed) - rng.integers(length), 0, DAYS - length)
            area = {"center_block": "center", "patch_block": "patch", "stripe_block": "stripe"}[mode]
            remove[index, start:start + length, channels(area, rng.integers(2))] = True
    return remove


def metrics(prediction, label, score):
    error = (prediction[score] - label[score]).astype("float64")
    if not len(error) or not np.isfinite(error).all():
        raise ValueError("Scoring requires nonempty and finite held-out values")
    return {
        "n": len(error), "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt(np.mean(error ** 2))), "bias": float(error.mean()),
    }


def baselines(values, mean, center=CENTER):
    linear = linear_interpolation(values[:, :, center:center + 1])[:, :, 0]
    no_center = ~np.isfinite(linear)
    linear[no_center] = mean
    neighbors = np.delete(values, center, axis=2)
    count = np.isfinite(neighbors).sum(axis=2)
    average = np.divide(np.nansum(neighbors, axis=2), count, out=linear.copy(), where=count > 0)
    return linear, average, no_center, count


def prepare():
    with np.load(REFERENCE, allow_pickle=False) as ref, np.load(PATCHES, allow_pickle=False) as patches:
        coords = ref["coords"]
        train_ids, held_ids, buffer_ids, blocks = spatial_split(coords)
        train_windows = []
        for year in (*YEARS, 2018):
            x = patches[f"patch_{year}"]
            np.testing.assert_allclose(x[:, :, CENTER], ref[f"core_{year}"][:, :, 0],
                                       rtol=0, atol=1e-6, equal_nan=True)
            ids = ref[f"pixels_{year}"]
            subset = train_ids[ids]
            if year != 2018:
                train_windows.append(x[subset])
        val_rows = np.flatnonzero(subset)
        truth = x[val_rows]
        rng = np.random.default_rng(20261113)
        vertical = rng.integers(2, size=len(x))[val_rows]
        random_mask = ref["random_mask_2018"][val_rows, :, 0].astype(bool)
        fixed = dict(coords=coords, train_ids=np.flatnonzero(train_ids),
                     held_ids=np.flatnonzero(held_ids), buffer_ids=np.flatnonzero(buffer_ids),
                     held_blocks=blocks, validation_rows=val_rows)
        calendar = ref["dates"].astype("datetime64[Y]")
        observed = ref["series"][calendar < np.datetime64("2018")][:, train_ids]
        mean, std = float(np.nanmean(observed)), float(np.nanstd(observed))
        validation = {}
        for scene in SCENES:
            remove = evaluation_remove(truth, random_mask, scene, vertical)
            visible, score = masked(truth, remove)
            sample, day = np.where(score)
            fixed[scene + "_remove"] = remove
            fixed[scene + "_score_index"] = np.column_stack(
                (val_rows[sample], ids[val_rows[sample]], ref["starts_2018"][val_rows[sample]] + day))
            validation[scene] = visible, score
        return np.concatenate(train_windows), truth[:, :, CENTER], validation, fixed, mean, std
