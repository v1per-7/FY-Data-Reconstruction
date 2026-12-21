"""Compiled EH kernels, equivalent to the readable core, without fast-math.

Only visible original observations are spatial donors. Complete spatial-stage
time series are computed before nearest-time fallback; fallback never recurses.
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange


@njit(cache=True, parallel=True)
def scene_sdi(fy, era, regions, slopes, offsets, reference_offsets, minimum=5):
    days, pixels = fy.shape
    temporal = np.full((days, len(reference_offsets)), np.nan)
    background = np.full(days, np.nan)
    for time_index in prange(days):
        t = np.int64(time_index)
        for k in range(len(reference_offsets)+1):
            j = t + reference_offsets[k] if k < len(reference_offsets) else t
            if j < 0 or j >= days:
                continue
            n, mean, m2 = 0, 0., 0.
            for p in range(pixels):
                value = fy[t, p]
                if not np.isfinite(value):
                    continue
                other = fy[j, p] if k < len(reference_offsets) else era[t, p]*slopes[regions[p]]+offsets[regions[p]]
                if not np.isfinite(other):
                    continue
                difference = value-other
                n += 1
                delta = difference-mean
                mean += delta/n
                m2 += delta*(difference-mean)
            if n >= minimum:
                std = np.sqrt(max(m2/n, 0.))
                if k < len(reference_offsets): temporal[t, k] = std
                else: background[t] = std
    return temporal, background


@njit(cache=True, parallel=True)
def spatial_queries(fy, era, regions, slopes, intercepts, positions, rows, cols,
                    reference_offsets, temporal_sdi, era_sdi, window_sizes,
                    similarity_offset, use_era, dx=1., dy=1., minimum=5):
    days = len(fy)
    out = np.full((days, len(positions)), np.nan, np.float32)
    flags = np.zeros((days, len(positions)), np.uint8)
    for k in prange(len(positions)):
        p = positions[k]
        row, col = p//cols, p%cols
        for t in range(days):
            value = fy[t, p]
            if np.isfinite(value):
                out[t,k] = value; flags[t,k] = 1
                continue
            chosen = 0
            for side in window_sizes:
                radius = side//2
                number = 0
                for rr in range(max(0,row-radius), min(rows,row+radius+1)):
                    for cc in range(max(0,col-radius), min(cols,col+radius+1)):
                        if np.isfinite(fy[t,rr*cols+cc]): number += 1
                if number >= minimum:
                    chosen = side; break
            if chosen == 0: continue
            radius = chosen//2
            numerator, denominator = 0., 0.
            for ref in range(len(reference_offsets)+int(use_era)):
                is_era = ref == len(reference_offsets)
                j = t if is_era else t + reference_offsets[ref]
                if j < 0 or j >= days: continue
                rp = era[t,p]*slopes[regions[p]]+intercepts[regions[p]] if is_era else fy[j,p]
                sdi = era_sdi[t] if is_era else temporal_sdi[t,ref]
                if not np.isfinite(rp) or not np.isfinite(sdi): continue
                sdi = max(sdi, 1e-10)
                for rr in range(max(0,row-radius), min(rows,row+radius+1)):
                    for cc in range(max(0,col-radius), min(cols,col+radius+1)):
                        q = rr*cols+cc
                        current = fy[t,q]
                        if q == p or not np.isfinite(current): continue
                        rq = era[t,q]*slopes[regions[q]]+intercepts[regions[q]] if is_era else fy[j,q]
                        if not np.isfinite(rq): continue
                        distance = np.sqrt(((rr-row)*dy)**2+((cc-col)*dx)**2)
                        weight = 1./(distance*(abs(rp-rq)+similarity_offset)*sdi)
                        numerator += weight*(rp+current-rq)
                        denominator += weight
            if denominator > 0:
                out[t,k] = numerator/denominator
                flags[t,k] = 2
    return out, flags


@njit(cache=True, parallel=True)
def nearest_stage(values, input_flags, max_distance=31):
    result, flags = values.copy(), input_flags.copy()
    days, pixels = values.shape
    for p in prange(pixels):
        left = np.full(days, -1, np.int32)
        right = np.full(days, -1, np.int32)
        last = -1
        for t in range(days):
            if np.isfinite(values[t,p]): last = t
            left[t] = last
        last = -1
        for t in range(days-1,-1,-1):
            if np.isfinite(values[t,p]): last = t
            right[t] = last
        for t in range(days):
            if np.isfinite(values[t,p]): continue
            a, b = left[t], right[t]
            da = t-a if a >= 0 else days+1
            db = b-t if b >= 0 else days+1
            if min(da, db) > max_distance: continue
            if da == db: result[t,p] = (values[a,p]+values[b,p])*.5
            elif da < db: result[t,p] = values[a,p]
            else: result[t,p] = values[b,p]
            flags[t,p] = 3
    return result, flags


@njit(cache=True, parallel=True)
def linear_queries(fy, positions, max_distance=31):
    days = len(fy)
    result = fy[:,positions].copy()
    flags = np.where(np.isfinite(result), np.uint8(1), np.uint8(0))
    for k in prange(len(positions)):
        p = positions[k]
        left = np.full(days,-1,np.int32)
        right = np.full(days,-1,np.int32)
        last = -1
        for t in range(days):
            if np.isfinite(fy[t,p]): last = t
            left[t] = last
        last = -1
        for t in range(days-1,-1,-1):
            if np.isfinite(fy[t,p]): last = t
            right[t] = last
        for t in range(days):
            if np.isfinite(result[t,k]): continue
            a,b = left[t],right[t]
            if a >= 0 and b >= 0 and t-a <= max_distance and b-t <= max_distance:
                result[t,k] = fy[a,p] + (fy[b,p]-fy[a,p])*(t-a)/(b-a)
                flags[t,k] = 5
            elif a < 0 and b >= 0 and b-t <= max_distance:
                result[t,k] = fy[b,p]; flags[t,k] = 6
            elif b < 0 and a >= 0 and t-a <= max_distance:
                result[t,k] = fy[a,p]; flags[t,k] = 6
    return result, flags


def predict(fy, era, grid, calibration, positions, profile, temporal_sdi=None, era_sdi=None, only_eh=None):
    """Return four matched methods; calibrated ERA fallback has a distinct flag."""
    shape = grid['domain'].shape
    fy, era = fy.reshape(len(fy),-1), era.reshape(len(era),-1)
    regions = grid['region'].ravel()
    slopes = np.asarray(calibration['slopes'])
    intercepts = np.asarray(calibration['intercepts'])
    refs = np.asarray(profile['reference_offsets'],np.int64)
    if temporal_sdi is None:
        temporal_sdi,era_sdi = scene_sdi(fy,era,regions,slopes,intercepts,refs)
    linear,linear_flags = linear_queries(fy,positions)
    background = (era[:,positions]*slopes[regions[positions]]+intercepts[regions[positions]]).astype(np.float32)
    observed = np.isfinite(fy[:,positions])
    direct = np.where(observed,fy[:,positions],background)
    direct_flags = np.where(observed,1,np.where(np.isfinite(direct),4,0)).astype(np.uint8)
    products, flags = [linear,direct], [linear_flags,direct_flags]
    for use_era in (False,True):
        if only_eh is not None and int(use_era)+2 != only_eh:
            products.append(np.full_like(linear,np.nan)); flags.append(np.zeros_like(linear_flags))
            continue
        spatial, flag = spatial_queries(fy,era,regions,slopes,intercepts,positions,*shape,refs,
                                       temporal_sdi,era_sdi,np.asarray(profile['window_sizes'],np.int64),
                                       profile['similarity_offset'],use_era,
                                       abs(grid['x'][1]-grid['x'][0])/25000,
                                       abs(grid['y'][1]-grid['y'][0])/25000)
        result,flag = nearest_stage(spatial,flag)
        if use_era:
            fallback = ~np.isfinite(result) & np.isfinite(background)
            result[fallback] = background[fallback]
            flag[fallback] = 4
        products.append(result); flags.append(flag)
    return np.asarray(products),np.asarray(flags)
