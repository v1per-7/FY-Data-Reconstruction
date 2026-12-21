"""Independent implementation of the EH core described by Yao et al. (2021).

Paper: https://doi.org/10.1109/TGRS.2021.3053284, equations (2)--(9).
This is a reading-based implementation, not the authors' official code or a
reproduction of their reported accuracy. Inputs must already be quality
controlled, co-registered and in compatible units; missing values are NaNs.

References may be nearby dates of the same product or aligned other products.
Use visible observations only: apply evaluation holdouts BEFORE preparing any
references, calibration or image-difference statistics. The spatial stage never
reuses its own predictions as observations. No ERA5/FY coordinate transform,
ERA5 bias fitting, deep training or physical suitability mask is supplied here.

Run a hand-checkable soil-moisture example: python eh_gapfill_core.py --demo
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np

UNFILLED, OBSERVED, EH_SPATIAL, TEMPORAL_NEAREST = 0, 1, 2, 3


@dataclass(frozen=True)
class EHConfig:
    # Native-pixel windows are FY-oriented examples, not the paper's kilometre
    # thresholds (21, 41, ..., 201 km on its 1-km LST grid).
    window_sizes: tuple[int, ...] = (3, 5, 7)
    min_target_valid: int = 5
    min_overlap: int = 5  # Extra stability guard for image-wide SDI estimation.
    similarity_offset: float = 1.0  # Paper: +1 in LST units; retune for VSM.
    epsilon: float = 1e-10
    pixel_spacing: tuple[float, float] = (1.0, 1.0)  # row, column; projected units

    def validate(self):
        sides = self.window_sizes
        if not sides or any(not isinstance(s, (int, np.integer)) or s < 1 or s % 2 != 1 for s in sides):
            raise ValueError("window_sizes must contain positive odd integers")
        if any(a >= b for a, b in zip(sides, sides[1:])):
            raise ValueError("window_sizes must be strictly increasing")
        if self.min_target_valid < 1 or self.min_overlap < 2:
            raise ValueError("min_target_valid >= 1 and min_overlap >= 2 required")
        positive = (self.similarity_offset, self.epsilon, *self.pixel_spacing)
        if len(self.pixel_spacing) != 2 or not np.isfinite(positive).all() or min(positive) <= 0:
            raise ValueError("offset, epsilon and both pixel spacings must be finite and positive")


@dataclass
class EHResult:
    vsm: np.ndarray
    source_flag: np.ndarray
    candidate_count: np.ndarray
    window_side: np.ndarray


def _array(values):
    array = np.asarray(values, dtype=np.float64)
    if np.isinf(array).any():
        raise ValueError("Use NaN for missing observations; infinite values are invalid")
    return array


def _days(times, length):
    days = _array(times)
    if days.shape != (length,) or not np.isfinite(days).all() or np.any(np.diff(days) <= 0):
        raise ValueError("times must be a finite, strictly increasing 1D array of day offsets")
    return days


def reference_difference_sdi(target, references, min_overlap=5):
    """Equation (8): population std of differences at shared visible pixels.

    SDI is image-wide, not a temporal correlation or an uncertainty estimate.
    For tiled processing, calculate this on the full scene/declared study area
    first, then pass the same SDIs to each tile (with a spatial halo).
    """
    target, references = _array(target), _array(references)
    if target.ndim != 2 or references.ndim != 3 or references.shape[1:] != target.shape:
        raise ValueError("Expected target[y,x] and references[reference,y,x]")
    if min_overlap < 2:
        raise ValueError("At least two shared observations are required for SDI")
    sdi = np.full(len(references), np.nan)
    for index, reference in enumerate(references):
        valid = np.isfinite(target) & np.isfinite(reference)
        if valid.sum() >= min_overlap:
            sdi[index] = np.std(target[valid] - reference[valid], ddof=0)
    return sdi


def fill_spatial(target, references, config=None, *, reference_sdi=None):
    """Apply adaptive windows and equations (2), (4)--(8) to one target image.

    Candidate = reference[p] + target[q] - reference[q], q != p.
    Weight = 1 / (distance * (abs(reference[p]-reference[q])+offset) * SDI).
    An epsilon floor handles zero SDI; log weights avoid overflow. Windows
    expand until the ORIGINAL target has min_target_valid observations. If that
    first qualifying window has no complete candidate triples, leave a gap for
    the temporal stage instead of inventing a value. All observations stay exact.
    """
    config = config or EHConfig()
    config.validate()
    target, references = _array(target), _array(references)
    if target.ndim != 2 or references.ndim != 3 or references.shape[1:] != target.shape:
        raise ValueError("Expected target[y,x] and references[reference,y,x]")
    if reference_sdi is None:
        sdi = reference_difference_sdi(target, references, config.min_overlap)
    else:
        sdi = _array(reference_sdi)
        if sdi.shape != (len(references),) or np.any(sdi < 0):
            raise ValueError("reference_sdi must have one nonnegative value (or NaN) per reference")

    observed = np.isfinite(target)
    output = target.copy()
    flags = np.where(observed, OBSERVED, UNFILLED).astype(np.uint8)
    count = np.zeros(target.shape, np.int32)
    window_side = np.zeros(target.shape, np.int32)
    height, width = target.shape
    for row, col in np.argwhere(~observed):
        for side in config.window_sizes:
            radius = side // 2
            top, bottom = max(0, row-radius), min(height, row+radius+1)
            left, right = max(0, col-radius), min(width, col+radius+1)
            if observed[top:bottom, left:right].sum() >= config.min_target_valid:
                window_side[row, col] = side
                break
        else:
            continue

        rr, cc = np.mgrid[top:bottom, left:right]
        distance = np.hypot((rr-row)*config.pixel_spacing[0], (cc-col)*config.pixel_spacing[1])
        current = target[top:bottom, left:right]
        candidates, log_weights = [], []
        for index, reference in enumerate(references):
            at_target = reference[row, col]
            if not np.isfinite(at_target) or not np.isfinite(sdi[index]):
                continue
            donor = reference[top:bottom, left:right]
            valid = np.isfinite(current) & np.isfinite(donor) & (distance > 0)
            if not valid.any():
                continue
            candidates.append(at_target + current[valid] - donor[valid])
            similarity = np.abs(at_target-donor[valid]) + config.similarity_offset
            log_weights.append(-np.log(distance[valid])-np.log(similarity)
                               -np.log(max(sdi[index], config.epsilon)))
        if candidates:
            predictions = np.concatenate(candidates)
            log_weight = np.concatenate(log_weights)
            weights = np.exp(log_weight-log_weight.max())
            output[row, col] = np.dot(predictions, weights)/weights.sum()
            count[row, col] = len(predictions)
            flags[row, col] = EH_SPATIAL
    return EHResult(output, flags, count, window_side)


def fill_temporal_nearest(values, times, *, source_flag=None, max_distance_days=None):
    """Equation (9): nearest-date carry; average two EQUALLY close dates.

    This is not distance-weighted linear interpolation. Input can be the EH
    spatial-stage series. All temporal donors come from this fixed input; newly
    carried values never recursively become donors. An optional distance cap is
    an explicit extension. With no available dates, a pixel remains unfilled.
    """
    values = _array(values)
    if values.ndim < 1 or values.shape[0] == 0:
        raise ValueError("Expected a nonempty time axis")
    days = _days(times, values.shape[0])
    if max_distance_days is not None and (not np.isfinite(max_distance_days) or max_distance_days < 0):
        raise ValueError("max_distance_days must be nonnegative or None")
    if source_flag is None:
        flags = np.where(np.isfinite(values), OBSERVED, UNFILLED).astype(np.uint8)
    else:
        flags = np.asarray(source_flag).copy()
        if flags.shape != values.shape or flags.dtype != np.uint8:
            raise ValueError("source_flag must be uint8 with the input shape")
        if np.any((~np.isfinite(values)) & (flags != UNFILLED)) or np.any(np.isfinite(values) & (flags == UNFILLED)):
            raise ValueError("source_flag must distinguish finite values and unfilled positions")
    output = values.copy()
    original = values.reshape(len(days), -1)
    filled, flag_flat = output.reshape(len(days), -1), flags.reshape(len(days), -1)
    for pixel in range(original.shape[1]):
        available = np.flatnonzero(np.isfinite(original[:, pixel]))
        if not len(available):
            continue
        for index in np.flatnonzero(~np.isfinite(original[:, pixel])):
            distances = np.abs(days[available]-days[index])
            nearest = distances.min()
            if max_distance_days is not None and nearest > max_distance_days:
                continue
            donors = available[distances == nearest]
            filled[index, pixel] = original[donors, pixel].mean()
            flag_flat[index, pixel] = TEMPORAL_NEAREST
    return output, flags


def temporal_outlier_mask(values, times, *, radius_days, threshold, min_neighbors=1):
    """Paper step 1: compare to a local temporal mean, excluding the target.

    Threshold and radius are mandatory, in the input variable's units and days.
    The paper's LST thresholds MUST NOT be copied to VSM. A wetting pulse can be
    real: this function is optional, not automatically applied by fill_spatial.
    """
    values = _array(values)
    if values.ndim < 1 or values.shape[0] == 0:
        raise ValueError("Expected a nonempty time axis")
    days = _days(times, values.shape[0])
    if not np.isfinite([radius_days, threshold]).all() or radius_days <= 0 or threshold <= 0 or min_neighbors < 1:
        raise ValueError("Positive finite radius, threshold and min_neighbors required")
    removed = np.zeros(values.shape, bool)
    for index, day in enumerate(days):
        neighbors = (np.abs(days-day) <= radius_days) & (days != day)
        context = values[neighbors]
        count = np.isfinite(context).sum(axis=0)
        mean = np.divide(np.nansum(context, axis=0), count,
                         out=np.zeros(values.shape[1:], dtype=float), where=count > 0)
        removed[index] = np.isfinite(values[index]) & (count >= min_neighbors) & (np.abs(values[index]-mean) >= threshold)
    clean = values.copy()
    clean[removed] = np.nan
    return clean, removed


def demo():
    # A hand-checkable change-transfer example in cm3/cm3, not real-data skill.
    reference = np.full((3, 3), .25)
    reference[1, 1] = .20
    target = reference + .03
    target[1, 1] = np.nan
    result = fill_spatial(target, reference[None], EHConfig(window_sizes=(3,), similarity_offset=.01))
    print(f"Known-reference value = 0.20; donor change = +0.03; expected = 0.23")
    print(f"EH estimate = {result.vsm[1,1]:.8f}; candidate triples = {result.candidate_count[1,1]}")
    temporal, _ = fill_temporal_nearest(np.array([.2, np.nan, .3]), [0, 1, 2])
    print(f"Equally close dates: 0.20 and 0.30; expected/actual = 0.25/{temporal[1]:.8f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="Print hand-checkable synthetic examples; writes no files")
    args = parser.parse_args()
    if args.demo:
        demo()
    else:
        parser.print_help()
