"""NASA LP DAAC original HDF-EOS tiles. Public catalogue and user-authorized download."""
import argparse, csv, hashlib, json, os, re, sys, time, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/experiments/fy3c_MODIS_20261215'
D=OUT/'details'
RAW=ROOT/'data/MODIS_061'
D.mkdir(parents=True, exist_ok=True)
RAW.mkdir(parents=True,exist_ok=True)
CMR='https://cmr.earthdata.nasa.gov/search/granules.json'
HOST='https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-protected/'
COL={'MOD44W':'C2565805847-LPCLOUD','MCD12Q1':'C2484079608-LPCLOUD'}
INDEX=D/'catalogue.csv'
def save(path,rows):
    tmp=path.with_suffix('.csv.part')
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)

def year_info(prod_year):
    name,year=prod_year
    session=requests.Session()
    session.mount('https://',HTTPAdapter(max_retries=Retry(total=4,backoff_factor=1,status_forcelist=(429,500,502,503,504))))
    args=dict(collection_concept_id=COL[name],temporal=f'{year}-01-01T00:00:00Z,{year}-12-31T23:59:59Z',page_size=500)
    resp=session.get(CMR,params=args,timeout=75)
    resp.raise_for_status()
    entries=resp.json()['feed']['entry']
    assert len(entries)==int(resp.headers['CMR-Hits'])>0
    result=[]
    for g in entries:
        stem=g['title']
        k=re.fullmatch(name+rf'\.A{year}001\.(h\d\dv\d\d)\.061\.\d+',stem)
        assert k,stem
        url=HOST+name+'.061/'+stem+'/'+stem+'.hdf'
        assert any(v.get('href')==url for v in g['links'])
        result.append(dict(product=name,year=year,tile=k.group(1),filename=stem+'.hdf',size_MiB=g['granule_size'],granule=g['id'],url=url))
    assert len(set(r['tile'] for r in result))==len(result)
    return sorted(result,key=lambda r:r['tile'])

def catalogue():
    with ThreadPoolExecutor(3) as pool:
        groups=list(pool.map(year_info,[(n,y) for n in COL for y in range(2014,2020)]))
    rows=[r for g in groups for r in g]
    save(INDEX,rows)
    status=[dict(product=g[0]['product'],year=g[0]['year'],count=len(g),size_MiB=round(sum(float(r['size_MiB']) for r in g),2)) for g in groups]
    save(D/'annual_files.csv',status)
    print(status)

def list_tiles():
    with INDEX.open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    for r in rows:
        stem=r['filename'].removesuffix('.hdf')
        if (r['product'] not in COL or not re.fullmatch(r['product']+r'\.A201[4-9]001\.h\d\dv\d\d\.061\.\d+',stem)
                or r['year']!=stem.split('.')[1][1:5] or r['tile']!=stem.split('.')[2]
                or r['url']!=HOST+r['product']+'.061/'+stem+'/'+stem+'.hdf'):
            raise ValueError('unexpected catalogue URL or product')
    return rows
def location(r):
    return RAW/r['product']/str(r['year'])/r['filename']
def state(stage,n):
    (D/'download_status.json').write_text(json.dumps(dict(state=stage,files=n)),encoding='utf8')

def local_login():
    import tkinter as tk
    from tkinter import ttk
    root=tk.Tk()
    root.title('FY-3C | Earthdata 本机授权')
    root.resizable(False,False)
    panel=ttk.Frame(root,padding=20)
    panel.pack()
    ttk.Label(panel,text='MODIS 061   /   Earthdata 本机授权',font=('Microsoft YaHei',13,'bold')).pack(anchor='w')
    ttk.Label(panel,text='请复制 NASA 个人页面生成的 User Token，点击下方输入框后按 Ctrl+V。\n只用于本次 NASA 数据下载，程序不会把令牌写入文件。',font=('Microsoft YaHei',10)).pack(anchor='w',pady=12)
    value=tk.StringVar()
    field=ttk.Entry(panel,textvariable=value,show='●',width=50,font=('Consolas',12),exportselection=False)
    field.pack(fill='x')
    msg=ttk.Label(panel,text='已输入 0 个字符')
    msg.pack(anchor='w',pady=8)
    row=ttk.Frame(panel)
    row.pack(fill='x')
    result=[]
    def submit(*_):
        item=value.get().strip()
        if not item or any(i.isspace() for i in item) or not item.isascii():
            msg.configure(text='请只粘贴令牌本身，不含说明文字。')
            return
        result.append(item)
        value.set('')
        root.destroy()
    def paste():
        field.focus_set()
        field.selection_range(0,'end')
        field.event_generate('<<Paste>>')
    value.trace_add('write',lambda *_:msg.configure(text=f'已输入 {len(value.get().strip())} 个字符'))
    ttk.Button(row,text='粘贴',command=paste).pack(side='left')
    ttk.Button(row,text='清空',command=lambda:value.set('')).pack(side='left',padx=7)
    ttk.Button(row,text='开始下载',command=submit).pack(side='right')
    root.bind('<Return>',submit)
    root.bind('<Escape>',lambda _:root.destroy())
    root.update_idletasks()
    root.geometry(f'+{max(0,(root.winfo_screenwidth()-root.winfo_width())//2)}+{max(0,(root.winfo_screenheight()-root.winfo_height())//2)}')
    root.attributes('-topmost',True)
    root.after(800,lambda:root.attributes('-topmost',False))
    field.focus_force()
    state('local_dialog_ready',sum(1 for _ in RAW.rglob('*.hdf')))
    root.mainloop()
    if not result:
        raise ValueError('Cancelled')
    return result.pop()

def download():
    import earthaccess
    import logging
    logging.disable(logging.CRITICAL)
    rows=list_tiles()
    # Start with a sample of temperate, glaciated, coastal and inland-water areas.
    examples=['h27v05','h19v04','h11v04','h18v02','h12v09','h23v05','h30v11']
    rows.sort(key=lambda r:(0 if r['year']=='2019' and r['tile'] in examples else 1,-int(r['year']),r['tile'],r['product']))
    available=[r for r in rows if location(r).exists()]
    if len(available)==len(rows):
        state('complete',len(rows))
        return
    state('awaiting_local_token',len(available))
    print('NASA Earthdata  |  MOD44W.061 + MCD12Q1.061  |  2014-2019')
    print('At urs.earthdata.nasa.gov use Generate Token, then copy the user token.')
    print('Use the separate graphical dialog. No password is needed.')
    try:
        os.environ['EARTHDATA_TOKEN']=local_login()
        auth=earthaccess.login(strategy='environment',persist=False)
        if not auth.authenticated:
            raise ValueError
    except (Exception,KeyboardInterrupt):
        state('login_incomplete',len(available))
        print('Earthdata login incomplete. Check your User Token.')
        return
    finally:
        os.environ.pop('EARTHDATA_TOKEN',None)
    state('downloading',len(available))
    thread=threading.local()
    def fetch(r):
        dest=location(r)
        dest.parent.mkdir(exist_ok=True,parents=True)
        if dest.exists():
            return True
        if not hasattr(thread,'http'):
            thread.http=earthaccess.get_requests_https_session()
        for i in range(4):
            try:
                with thread.http.get(r['url'],timeout=(20,100),stream=True) as response:
                    if response.status_code in (401,403) or 'html' in response.headers.get('Content-Type',''):
                        return False
                    response.raise_for_status()
                    tmp=dest.with_suffix('.hdf.part')
                    digest=hashlib.sha256()
                    with tmp.open('wb') as out:
                        for chunk in response.iter_content(1024*256):
                            out.write(chunk)
                            digest.update(chunk)
                    with tmp.open('rb') as f:
                        if f.read(4)!=b'\x0e\x03\x13\x01':
                            return False
                    if response.headers.get('Content-Length') and int(response.headers['Content-Length'])!=tmp.stat().st_size:
                        raise ValueError
                    dest.with_suffix('.sha256').write_text(digest.hexdigest(),encoding='ascii')
                    tmp.replace(dest)
                    return True
            except (requests.RequestException,ValueError):
                time.sleep(2**i)
        return False
    pending=[r for r in rows if not location(r).exists()]
    if not fetch(pending[0]):
        print('NASA did not supply HDF. Please verify the Earthdata LP DAAC application authorization.')
        state('access_incomplete',len(available))
        return
    n=len(available)+1
    state('downloading',n)
    with ThreadPoolExecutor(4) as pool:
        for start in range(1,len(pending),20):
            ok=list(pool.map(fetch,pending[start:start+20]))
            n+=sum(ok)
            state('downloading',n)
            print(f'{n} / {len(rows)} HDF')
            if not any(ok):
                break
    state('complete' if n==len(rows) else 'partial',n)
    print(f'Finished. {n} / {len(rows)} HDF.')
if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('action',choices=['catalogue','download'])
    cmd=arg.parse_args().action
    if cmd=='catalogue':
        catalogue()
    else:
        download()
