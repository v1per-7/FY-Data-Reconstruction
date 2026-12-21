"""2018 development + frozen 2019 annual EH comparison and global native-grid prototype.

Run with D:/PythonEnvs/fy3c-eh/Scripts/python.exe. No GPU is needed.
Run directory is immutable by stage; use a new directory for a different design.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
from datetime import date
import json
import os
from pathlib import Path
import sys
import traceback

os.environ.setdefault('NUMBA_NUM_THREADS','4')
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import h5py
import netCDF4
import numpy as np
from numba import set_num_threads

from fy3c_eh_data import ROOT, SHAPE, SEED, log, write_json, prepare_data, year_dates
from fy3c_eh_compute import predict, scene_sdi

METHODS = ['Linear','Corrected ERA5','FY EH','FY+ERA5 EH']
CASES = ['random20','pixel14','patch9x9_7','whole_day']
PROFILES = [dict(name=f'{name}_s{offset}',window_sizes=windows,reference_offsets=refs,similarity_offset=offset)
            for name,windows,refs in [('near',[3,5,9],[-7,-3,-1,1,3,7]),
                                      ('wide',[3,5,9,15],[-15,-7,-3,-1,1,3,7,15])]
            for offset in (.01,.05)]


@contextmanager
def open_netcdf(path, mode):
    # The bundled Windows NetCDF C library cannot open Unicode paths. A local
    # ASCII basename works without moving products outside the project.
    previous=Path.cwd()
    try:
        os.chdir(Path(path).parent)
        with netCDF4.Dataset(Path(path).name,mode) as handle:
            yield handle
    finally:
        os.chdir(previous)


def save_csv(path, rows):
    if not rows: return
    with Path(path).open('w',newline='',encoding='utf-8-sig') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def metric(truth,estimate,mask):
    eligible=int(mask.sum())
    ok=mask & np.isfinite(estimate)
    y,x=truth[ok].astype(float),estimate[ok].astype(float)
    if not len(y):
        return dict(targets=eligible,scored=0,coverage=0.,rmse=None,mae=None,bias=None,pearson=None)
    error=x-y
    corr=float(np.corrcoef(x,y)[0,1]) if np.std(x)>0 and np.std(y)>0 else None
    return dict(targets=eligible,scored=len(y),coverage=len(y)/eligible if eligible else 0.,
                rmse=float(np.sqrt(np.mean(error**2))),mae=float(np.mean(abs(error))),
                bias=float(error.mean()),pearson=corr)


def balanced_positions(grid, number=4096):
    counts=grid['observed_days_2018'].ravel()
    region=grid['region'].ravel()
    # No 2019 data or ERA agreement is used to choose the cohort.
    eligible=np.flatnonzero(counts>=20)
    rng=np.random.default_rng(SEED)
    groups=[eligible[(region[eligible]==r)&(np.digitize(counts[eligible],[60,150])==g)]
            for r in range(24) for g in range(3)]
    groups=[g.copy() for g in groups if len(g)]
    for group in groups: rng.shuffle(group)
    selected=[]; depth=0
    while len(selected)<min(number,len(eligible)):
        for group in groups:
            if depth<len(group): selected.append(int(group[depth]))
            if len(selected)>=number: break
        depth+=1
    return np.asarray(selected,np.int64)


def robust_line(x,y,kind):
    if kind=='none': return 1.,0.
    if kind=='offset': return 1.,float(np.mean(y-x))
    matrix=np.column_stack((x,np.ones_like(x)))
    beta=np.linalg.lstsq(matrix,y,rcond=None)[0]
    for _ in range(30):
        residual=y-matrix@beta
        scale=max(1.4826*np.median(np.abs(residual-np.median(residual))),.005)
        weights=np.minimum(1.,1.35*scale/np.maximum(abs(residual),1e-12))
        root=np.sqrt(weights)
        updated=np.linalg.lstsq(matrix*root[:,None],y*root,rcond=None)[0]
        if np.max(abs(updated-beta))<1e-8: beta=updated; break
        beta=updated
    # An inverted or numerically unidentified moisture response is not used.
    if not np.isfinite(beta).all() or beta[0]<=0 or np.std(x)<.005:
        return robust_line(x,y,'offset')
    return float(beta[0]),float(beta[1])


def fit_calibration(x,y,regions,selection,choose_types=None):
    slopes=np.ones(24); intercepts=np.zeros(24)
    for region in range(24):
        mask=selection & (regions==region)
        if mask.sum()<100: mask=selection
        a,b=robust_line(x[mask],y[mask],choose_types[region] if choose_types else 'huber')
        slopes[region],intercepts[region]=a,b
    return dict(slopes=slopes.tolist(),intercepts=intercepts.tolist())


def calibration_development(fy,era,positions,grid,output):
    rng=np.random.default_rng(SEED+1)
    fy,era=fy.reshape(365,-1),era.reshape(365,-1)
    region_map=grid['region'].ravel()
    months=np.array([d.month for d in year_dates(2018)])
    xs,ys,rs,ts,ps=[],[],[],[],[]
    # Cap at two random pairs per pixel/month: frequently observed pixels and
    # months cannot overwhelm the fit solely by having more retrievals.
    for p in positions:
        valid=np.isfinite(fy[:,p]) & np.isfinite(era[:,p])
        for month in range(1,13):
            candidates=np.flatnonzero(valid & (months==month))
            if not len(candidates): continue
            chosen=rng.choice(candidates,min(2,len(candidates)),replace=False)
            xs.extend(era[chosen,p]); ys.extend(fy[chosen,p])
            rs.extend([int(region_map[p])]*len(chosen)); ts.extend(chosen); ps.extend([int(p)]*len(chosen))
    x,y,regions,days,pixels=map(np.asarray,(xs,ys,rs,ts,ps))
    folds=np.array([(date(2018,1,1).fromordinal(date(2018,1,1).toordinal()+int(t)).month-1)//3 for t in days])
    types=['none','offset','huber']
    predictions=np.full((3,len(x)),np.nan)
    for fold in range(4):
        train=folds!=fold; valid=folds==fold
        for k,kind in enumerate(types):
            calibration=fit_calibration(x,y,regions,train,[kind]*24)
            a,b=np.asarray(calibration['slopes']),np.asarray(calibration['intercepts'])
            predictions[k,valid]=x[valid]*a[regions[valid]]+b[regions[valid]]
    choices=[]; table=[]
    for region in range(24):
        mask=regions==region
        if mask.sum()<100: mask=np.ones(len(x),bool)
        errors=np.mean((predictions[:,mask]-y[mask])**2,axis=1)
        best=int(np.argmin(errors))
        # Prefer simpler mapping if its CV RMSE is within 1% of the best.
        for k in range(best):
            if np.sqrt(errors[k])<=1.01*np.sqrt(errors[best]): best=k; break
        choices.append(types[best])
        table.append(dict(region=region,pairs=int((regions==region).sum()),
                          pixels=int(len(np.unique(pixels[regions==region]))),selected=types[best],
                          cv_rmse_none=float(np.sqrt(errors[0])),cv_rmse_offset=float(np.sqrt(errors[1])),
                          cv_rmse_huber=float(np.sqrt(errors[2]))))
    all_rows=np.ones(len(x),bool)
    final=fit_calibration(x,y,regions,all_rows,choices)
    fold_models=[fit_calibration(x,y,regions,folds!=fold,choices) for fold in range(4)]
    for region,row in enumerate(table): row.update(a=final['slopes'][region],b=final['intercepts'][region])
    save_csv(output/'details/calibration_regions.csv',table)
    info=dict(final=final,fold_models=fold_models,selected_types=choices,pairs=len(x),
              cv='four contiguous quarterly folds in 2018; no 2019 pairs; all-date correction coefficients fixed for each development fold',
              sampling='at most two common-valid dates per sampled pixel per month',
              regions='24 provisional geographic regions: 6 longitude sectors x latitude zones <-30, -30..0, 0..30, >=30',
              huber='IRLS; threshold 1.35 * residual MAD scale, minimum scale .005; positive finite slope; small/unstable regions fall back',
              final_fit='refit chosen mapping on all eligible 2018 calibration pairs')
    write_json(output/'details/calibration.json',info)
    log(f'Calibration: {len(x):,} balanced 2018 pairs; choices={dict((kind,choices.count(kind)) for kind in types)}')
    return info


def masked_case(truth,case,year,cache):
    # A single work file is overwritten after each case; no full-array copies
    # are retained in reports. All reference dates see the same removed values.
    masked=np.lib.format.open_memmap(cache/'masked_work.npy',mode='w+',dtype=np.float32,shape=truth.shape)
    masked[:]=truth
    flat=masked.reshape(365,-1)
    rng=np.random.default_rng(SEED+{'random20':10,'pixel14':20,'patch9x9_7':30,'whole_day':40}[case])
    dates=year_dates(year); months=np.array([d.month for d in dates])
    if case=='random20':
        for t in range(365): flat[t,rng.random(flat.shape[1])<.2]=np.nan
    elif case=='whole_day':
        for month in range(1,13):
            flat[np.flatnonzero(months==month)[14]]=np.nan
    else:
        ids=np.arange(flat.shape[1])
        if case=='patch9x9_7': ids=(ids//SHAPE[1]//9)*((SHAPE[1]+8)//9)+(ids%SHAPE[1]//9)
        length=14 if case=='pixel14' else 7
        for month in range(1,13):
            times=np.flatnonzero(months==month)
            # Identical seven-day date block for every pixel of a 9x9 tile.
            starts=((ids*2654435761+month*2246822519+SEED)%(len(times)-length+1)).astype(np.int16)
            for day,t in enumerate(times): flat[t,(day>=starts)&(day<starts+length)]=np.nan
    masked.flush()
    return masked


def profile_sdi(masked,era,grid,calibration,profile):
    return scene_sdi(masked.reshape(365,-1),era.reshape(365,-1),grid['region'].ravel(),
                     np.asarray(calibration['slopes']),np.asarray(calibration['intercepts']),
                     np.asarray(profile['reference_offsets'],np.int64))


def develop(fy,era,grid,positions,calibration,output):
    cache=output/'details/data'
    # Spread the smaller development cohort across the balanced master order.
    positions=positions[np.linspace(0,len(positions)-1,min(512,len(positions)),dtype=int)]
    truth=fy.reshape(365,-1)[:,positions]
    quarters=np.array([(d.month-1)//3 for d in year_dates(2018)])
    accumulated={p['name']:{2:[],3:[]} for p in PROFILES}
    rows=[]
    for case in CASES[:3]:
        masked=masked_case(fy,case,2018,cache)
        score=np.isfinite(truth)&~np.isfinite(masked.reshape(365,-1)[:,positions])
        temporal_cache={}
        for p in (PROFILES[0],PROFILES[2]):
            st,_=profile_sdi(masked,era,grid,calibration['final'],p)
            temporal_cache[tuple(p['reference_offsets'])]=st
        for fold in range(4):
            cal=calibration['fold_models'][fold]
            _,se=scene_sdi(masked.reshape(365,-1),era.reshape(365,-1),grid['region'].ravel(),
                          np.asarray(cal['slopes']),np.asarray(cal['intercepts']),np.array([],np.int64))
            fold_score=score & (quarters[:,None]==fold)
            fold_predictions=[]
            for profile in PROFILES:
                predictions,_=predict(masked,era,grid,cal,positions,profile,
                                      temporal_cache[tuple(profile['reference_offsets'])],se)
                fold_predictions.append(predictions)
            for profile,predictions in zip(PROFILES,fold_predictions):
                for method in (2,3):
                    result=metric(truth,predictions[method],fold_score)
                    common=fold_score & np.isfinite(np.asarray(fold_predictions)[:,method]).all(axis=0)
                    common_result=metric(truth,predictions[method],common)
                    accumulated[profile['name']][method].append(common_result['mae'])
                    rows.append(dict(case=case,fold=fold,profile=profile['name'],method=METHODS[method],
                                     common_mae=common_result['mae'],common_scored=common_result['scored'],**result))
            log(f'2018 development: {case}, quarter {fold+1}/4 complete')
        del masked
    selected={}
    for method in (2,3):
        best=min(PROFILES,key=lambda p:np.mean(accumulated[p['name']][method]))
        selected[METHODS[method]]=best
    save_csv(output/'details/development_metrics.csv',rows)
    write_json(output/'details/selected_parameters.json',selected)
    log('Frozen EH profiles: '+json.dumps(selected,ensure_ascii=False))
    return selected


def predict_selected(fy,era,grid,cal,positions,selected,sdis=None):
    products=flags=None
    for method in (2,3):
        profile=selected[METHODS[method]]
        name=profile['name']
        if sdis is not None: st,se=sdis[name]
        else: st,se=profile_sdi(fy,era,grid,cal,profile)
        values,source=predict(fy,era,grid,cal,positions,profile,st,se,only_eh=method)
        if products is None: products,flags=values,source
        else: products[method],flags[method]=values[method],source[method]
    return products,flags


def evaluate(fy,era,grid,positions,calibration,selected,output):
    truth=fy.reshape(365,-1)[:,positions]
    months=np.array([d.month for d in year_dates(2019)])
    rows=[]; monthly=[]; contributions=[]
    rng=np.random.default_rng(SEED+80)
    clustered=[]
    for case in CASES:
        masked=masked_case(fy,case,2019,output/'details/data')
        score=np.isfinite(truth)&~np.isfinite(masked.reshape(365,-1)[:,positions])
        predictions,flags=predict_selected(masked,era,grid,calibration['final'],positions,selected)
        common=score&np.isfinite(predictions).all(axis=0)
        for method in range(4):
            rows.append(dict(case=case,method=METHODS[method],**metric(truth,predictions[method],score),
                             common_rmse=metric(truth,predictions[method],common)['rmse'],common_scored=int(common.sum())))
            for month in range(1,13):
                month_mask=score & (months[:,None]==month)
                monthly.append(dict(case=case,month=month,method=METHODS[method],**metric(truth,predictions[method],month_mask)))
            for flag in (0,1,2,3,4,5,6):
                contributions.append(dict(case=case,method=METHODS[method],source_flag=flag,
                                          targets=int(score.sum()),count=int((score&(flags[method]==flag)).sum())))
        # Paired pixel-cluster bootstrap; temporal observations stay together.
        for competitor in (0,1,2):
            mask=score&np.isfinite(predictions[3])&np.isfinite(predictions[competitor])
            n=mask.sum(axis=0)
            sq_a=np.where(mask,(predictions[3]-truth)**2,0).sum(axis=0)
            sq_b=np.where(mask,(predictions[competitor]-truth)**2,0).sum(axis=0)
            differences=[]
            for _ in range(400):
                sample=rng.integers(0,len(positions),len(positions)); count=n[sample].sum()
                if count: differences.append(float(np.sqrt(sq_a[sample].sum()/count)-np.sqrt(sq_b[sample].sum()/count)))
            clustered.append(dict(case=case,comparison=f'FY+ERA5 EH minus {METHODS[competitor]}',
                                  rmse_difference=float(np.sqrt(sq_a.sum()/n.sum())-np.sqrt(sq_b.sum()/n.sum())),
                                  ci95_low=float(np.quantile(differences,.025)),ci95_high=float(np.quantile(differences,.975)),
                                  common_scored=int(n.sum())))
        np.savez_compressed(output/f'details/evaluation_{case}_2019.npz',truth=truth,predictions=predictions,
                            flags=flags,score_mask=score,positions=positions)
        log(f'2019 {case}: hidden valid targets={score.sum():,}; RMSE='+
            ', '.join(f"{r['method']}={r['rmse']:.5f}" for r in rows[-4:]))
        del masked
    save_csv(output/'core_results/04_metrics_2019.csv',rows)
    save_csv(output/'details/monthly_metrics_2019.csv',monthly)
    save_csv(output/'details/source_contributions_2019.csv',contributions)
    save_csv(output/'details/paired_pixel_bootstrap_2019.csv',clustered)
    write_json(output/'details/evaluation_summary.json',dict(metrics=rows,monthly=monthly,bootstrap=clustered))
    return rows


def natural_product(fy,era,grid,calibration,selected,output):
    """Process every original FY grid cell and all 365 days, row blocks on disk."""
    target=output/'products/FY3C_EH_comparison_2019_daily_provisional.nc'
    target.parent.mkdir(exist_ok=True)
    staging=target.with_suffix('.nc.partial')
    sdis={}
    for profile in selected.values():
        if profile['name'] not in sdis:
            sdis[profile['name']]=profile_sdi(fy,era,grid,calibration['final'],profile)
    stats={method:dict(domain_missing=0,filled=0,unfilled=0,physical_clipped=0,observations_preserved=0,
                       eh_spatial=0,temporal_nearest=0,era_direct=0,linear=0,endpoint_nearest=0) for method in METHODS}
    domain=grid['domain']
    with open_netcdf(staging,'w') as nc:
        nc.createDimension('method',4); nc.createDimension('time',365)
        nc.createDimension('y',SHAPE[0]); nc.createDimension('x',SHAPE[1])
        time_var=nc.createVariable('time','i4',('time',)); time_var[:]=np.arange(365)
        time_var.units='days since 2019-01-01 00:00:00'; time_var.calendar='proleptic_gregorian'
        for name,dim,units in [('x','x','m'),('y','y','m'),('latitude','y','degrees_north'),('longitude','x','degrees_east')]:
            variable=nc.createVariable(name,'f8',(dim,)); variable[:]=grid[name]; variable.units=units
        mapping=nc.createVariable('crs','i4'); mapping.assignValue(0)
        mapping.grid_mapping_name='lambert_cylindrical_equal_area'; mapping.standard_parallel=30.
        mapping.longitude_of_central_meridian=0.; mapping.false_easting=0.; mapping.false_northing=0.
        mapping.semi_major_axis=6378137.; mapping.inverse_flattening=298.257223563
        mapping.spatial_ref=__import__('pyproj').CRS(6933).to_wkt()
        mapping.comment='PROVISIONAL geolocation inferred from HDF corners; not an officially verified FY CRS'
        method_var=nc.createVariable('method','i1',('method',)); method_var[:]=np.arange(4)
        method_var.flag_values=np.arange(4,dtype=np.int8); method_var.flag_meanings='linear corrected_era5 fy_eh fy_era5_eh'
        variable=nc.createVariable('vsm','f4',('method','time','y','x'),zlib=True,complevel=2,
                                   chunksizes=(1,31,16,128),fill_value=np.float32(np.nan))
        variable.units='m3 m-3'; variable.grid_mapping='crs'; variable.coordinates='latitude longitude'
        source=nc.createVariable('source_flag','u1',variable.dimensions,zlib=True,complevel=2,chunksizes=(1,31,16,128))
        source.flag_values=np.arange(7,dtype=np.uint8)
        source.flag_meanings='unfilled original_fy eh_spatial temporal_nearest corrected_era5 linear_interpolation endpoint_nearest'
        quality=nc.createVariable('quality_flag','u1',variable.dimensions,zlib=True,complevel=2,chunksizes=(1,31,16,128))
        quality.flag_masks=np.array([1,2,4,8,16],np.uint8)
        quality.flag_meanings='outside_2018_domain original_day_file_missing reconstruction physically_clipped provisional_geolocation'
        maskvar=nc.createVariable('reconstruction_domain','u1',('y','x'),zlib=True)
        maskvar[:]=domain.astype(np.uint8)
        maskvar.comment='FY-observable in 2018; not independent physical land or retrieval suitability mask'
        missing=nc.createVariable('original_day_file_missing','u1',('time',))
        missing[:]=np.array([d==date(2019,6,19) for d in year_dates(2019)],np.uint8)
        nc.title='FY3C 2019 annual offline EH comparison; experimental native-grid prototype'
        nc.Conventions='CF-1.10'; nc.history='2018 development; frozen coefficients and EH profiles applied to 2019; original FY values retained'
        nc.grid_status='PROVISIONAL EPSG:6933; not the final 0.1-degree product'
        nc.temporal_context='offline; future observations allowed; within-calendar-year data only'
        for first in range(0,SHAPE[0],16):
            last=min(first+16,SHAPE[0]); cells=(last-first)*SHAPE[1]
            positions=np.arange(first*SHAPE[1],last*SHAPE[1],dtype=np.int64)
            selected_positions=positions[domain[first:last].ravel()]
            original=fy[:,first:last,:].reshape(365,cells)
            missing_targets=~np.isfinite(original)&domain[first:last].ravel()[None,:]
            # Keep observations outside the reconstruction domain, but never
            # extrapolate new values there based on the 2019 test-year mask.
            values=np.broadcast_to(original,(4,365,cells)).copy()
            flags=np.where(np.isfinite(values),1,0).astype(np.uint8)
            if len(selected_positions):
                result,source_flags=predict_selected(fy,era,grid,calibration['final'],selected_positions,selected,sdis)
                local=selected_positions-first*SHAPE[1]
                values[:,:,local]=result; flags[:,:,local]=source_flags
            for method,name in enumerate(METHODS):
                raw=values[method]
                observed=np.isfinite(original)
                np.testing.assert_array_equal(raw[observed],original[observed])
                clipping=(~observed)&np.isfinite(raw)&((raw<0)|(raw>1.00000005))
                raw[clipping]=np.clip(raw[clipping],0.,1.00000005)
                st=stats[name]
                st['domain_missing']+=int(missing_targets.sum())
                st['filled']+=int((missing_targets&np.isfinite(raw)).sum())
                st['unfilled']+=int((missing_targets&~np.isfinite(raw)).sum())
                st['physical_clipped']+=int(clipping.sum()); st['observations_preserved']+=int(observed.sum())
                for code,label in [(2,'eh_spatial'),(3,'temporal_nearest'),(4,'era_direct'),(5,'linear'),(6,'endpoint_nearest')]:
                    st[label]+=int((missing_targets&(flags[method]==code)).sum())
                q=np.full((365,cells),16,np.uint8)
                q[:,~domain[first:last].ravel()]|=1
                q[169]|=2  # June 19, zero-based day offset.
                q[(flags[method]>1)]|=4; q[clipping]|=8
                variable[method,:,first:last,:]=raw.reshape(365,last-first,SHAPE[1])
                source[method,:,first:last,:]=flags[method].reshape(365,last-first,SHAPE[1])
                quality[method,:,first:last,:]=q.reshape(365,last-first,SHAPE[1])
            nc.sync()
            log(f'2019 full product: native rows {last}/{SHAPE[0]} complete')
    staging.replace(target)
    for st in stats.values(): st['fill_fraction']=st['filled']/st['domain_missing']
    info=dict(path=str(target),methods=stats,domain_pixels=int(domain.sum()),
              unresolved_are_nan=True,observed_values_exactly_preserved=True,
              artificial_evaluation_unclipped=True,natural_product_only_physical_clip=[0.,1.00000005],
              uncertainty='not provided; source/quality flags are not calibrated uncertainty')
    write_json(output/'details/natural_product_summary.json',info)
    log('Global annual experimental product complete.')
    return info


def main():
    if hasattr(sys.stdout,'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'archive/02_ERA5辅助实验/fy3c_eh_comparison/run_20261116_v1')
    parser.add_argument('--stage',choices=['all','development','evaluation','product','report'],default='all')
    args=parser.parse_args(); output=args.output.resolve()
    (output/'details').mkdir(parents=True,exist_ok=True); (output/'core_results').mkdir(exist_ok=True)
    if args.stage in ('all','development') and (output/'details/selected_parameters.json').exists():
        parser.error('This run already has frozen parameters; use a new --output directory for fresh development.')
    set_num_threads(4)
    state=dict(status='running',stage=args.stage,output=str(output))
    write_json(output/'status.json',state)
    try:
        if args.stage=='report':
            from report_fy3c_eh_comparison import report
            report(output)
        else:
            prepared=prepare_data(output)
            cache=output/'details/data'
            grid=dict(np.load(cache/'grid.npz'))
            positions=balanced_positions(grid)
            np.save(output/'details/evaluation_positions.npy',positions)
            config=dict(seed=SEED,methods=METHODS,development_year=2018,evaluation_year=2019,
                        evaluation_pixels=len(positions),cohort='2018 >=20 valid days; balanced region and observation-count strata; not area-weighted global sample',
                        cases=CASES,profiles=PROFILES,nearest_time_cap_days=31,
                        interpolation='two bracketing observations each <=31 days; one-sided nearest outside the observed span of the calendar-year input, distance <=31 days',
                        real_missing_domain=prepared['domain_definition'],
                        evaluation='all 12 months; same mask per method; only originally FY-valid targets; prior exploratory test year, not blind test',
                        reference_sdi='full masked native image; original visible FY only; no prediction reuse in spatial stage',
                        preparation=prepared,dependencies=dict(numpy=np.__version__,python=sys.version,netCDF4=netCDF4.__version__))
            write_json(output/'config.json',config)
            if args.stage in ('all','development'):
                fy=np.load(cache/'fy_2018.npy',mmap_mode='r'); era=np.load(cache/'era_2018.npy',mmap_mode='r')
                calibration=calibration_development(fy,era,positions,grid,output)
                selected=develop(fy,era,grid,positions,calibration,output)
                del fy,era
            else:
                calibration=json.loads((output/'details/calibration.json').read_text(encoding='utf-8'))
                selected=json.loads((output/'details/selected_parameters.json').read_text(encoding='utf-8'))
            fy=np.load(cache/'fy_2019.npy',mmap_mode='r'); era=np.load(cache/'era_2019.npy',mmap_mode='r')
            if args.stage in ('all','evaluation'): evaluate(fy,era,grid,positions,calibration,selected,output)
            if args.stage in ('all','product'): natural_product(fy,era,grid,calibration,selected,output)
            if args.stage=='all':
                from report_fy3c_eh_comparison import report
                report(output)
            work=cache/'masked_work.npy'
            if work.exists(): work.unlink()
        state.update(status='complete')
        write_json(output/'status.json',state)
    except Exception as exc:
        state.update(status='failed',error=str(exc),traceback=traceback.format_exc())
        write_json(output/'status.json',state)
        raise


if __name__=='__main__': main()
