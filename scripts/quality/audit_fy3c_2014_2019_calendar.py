"""Daily archive audit. Counts refer to the full native array, prior to any land mask."""
from datetime import date, timedelta
from pathlib import Path
from collections import defaultdict,Counter
from itertools import groupby
import csv
import json
import re

import h5py
import numpy as np
from build_fy3c_inventory import attr, parse_product_date

PROJECT=Path(__file__).resolve().parents[2]
SOURCE=Path(r'D:\风云数据\FY-3C_VSM')
OUT=PROJECT/'outputs/diagnostics/fy3c_missing_morphology/2014_2019_file_audit_20261214'
DETAIL=OUT/'details'
START,END=date(2014,1,1),date(2020,1,1)
DAYS=[START+timedelta(days=i) for i in range((END-START).days)]


def inventory(folder):
    records=defaultdict(list)
    for f in folder.rglob('*.HDF'):
        if not re.fullmatch(r'FY3C_MWRIX_GBAL_L2_VSM_MLT_ESD_\d{8}_POAD_025KM_MS\.HDF',f.name,re.I):
            continue
        d=parse_product_date(f.name)
        if d is not None and START<=d<END:
            records[d].append(f)
    return records


def coverage(h):
    arrays=[]
    for key in ('VSM_A','VSM_D'):
        ds=h[key]
        if ds.shape!=(586,1383):
            raise ValueError('unexpected '+key+' shape')
        raw=ds[:]
        lo,hi=np.asarray(ds.attrs['valid_range']).ravel()
        arrays.append((raw!=attr(ds.attrs,'FillValue'))&(raw>=lo)&(raw<=hi))
    a,b=arrays
    common=int((a&b).sum())
    na,nb=int(a.sum()),int(b.sum())
    return dict(both=common,a_only=na-common,d_only=nb-common,
                neither=a.size-na-nb+common,all_fill_or_invalid=(na==0 or nb==0))


def write(name,records):
    with (DETAIL/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in records for k in row)))
        w.writeheader()
        w.writerows(records)


def main():
    primary=inventory(SOURCE)
    copies=inventory(PROJECT/'data')
    if not primary:
        raise FileNotFoundError(SOURCE)
    DETAIL.mkdir(parents=True,exist_ok=True)
    rows=[]
    for day in DAYS:
        paths=primary.get(day,[])
        row=dict(date=day.isoformat(),files=len(paths),copies=len(copies.get(day,[])),
                 status='absent' if not paths else 'duplicate')
        if len(paths)==1:
            try:
                with h5py.File(paths[0]) as h:
                    row.update(path=str(paths[0]),quality=attr(h.attrs,'Data Quality'),
                               begin=attr(h.attrs,'Observing Beginning Date'),
                               end=attr(h.attrs,'Observing Ending Date'))
                    row.update(coverage(h))
                    row['status']='check_orbit' if row['all_fill_or_invalid'] else 'readable'
            except (OSError,ValueError,KeyError,TypeError) as e:
                row.update(status='read_error',error=str(e))
        rows.append(row)
    gaps=[]
    for unavailable,block in groupby(rows,lambda r:r['status']=='absent'):
        if unavailable:
            seq=list(block)
            gaps.append(dict(start=seq[0]['date'],end=seq[-1]['date'],days=len(seq)))
    yearly=[]
    for y,block in groupby(rows,lambda r:r['date'][:4]):
        z=list(block)
        seen=[r for r in z if r['files']]
        yearly.append(dict(year=y,days=len(z),available=len(seen),absent=len(z)-len(seen),
                           first=seen[0]['date'] if seen else '',last=seen[-1]['date'] if seen else '',
                           readable=sum(r['status']=='readable' for r in z)))
    assert sum(r['days'] for r in gaps)==sum(r['absent'] for r in yearly)
    write('daily.csv',rows)
    write('gaps.csv',gaps)
    write('years.csv',yearly)
    report=dict(source=str(SOURCE),days=len(rows),status=Counter(r['status'] for r in rows),
                date_check=sum(r['date']!=r.get('begin') for r in rows if 'begin' in r),
                local_only=sorted(d.isoformat() for d in copies if d not in primary),
                quality=Counter(str(r['quality']) for r in rows if 'quality' in r))
    (DETAIL/'audit.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf8')
    print(report,yearly,gaps)
    print([r['date'] for r in rows if r['status'] not in ('absent','readable')][:30])


if __name__=='__main__':
    main()
