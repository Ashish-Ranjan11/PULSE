"""Serve live telemetry or build a portable, recorded benchmark report."""
import argparse
import csv
import json
import math
import statistics
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

BASE = Path('benchmarks/stage6c')
DOCS = Path('docs')
SELECTED = ('bot_20261213_235153', 'bot_20261214_001901', 'play_20261213_235853')
STAGE6G = [
    {'scenario':'IID','sizeaware':61.92,'byteaware':65.25,'fixed':61.93},
    {'scenario':'Capacity collapse','sizeaware':78.55,'byteaware':68.03,'fixed':71.82},
    {'scenario':'Burst loss','sizeaware':69.60,'byteaware':78.52,'fixed':69.39},
    {'scenario':'Combined','sizeaware':108.44,'byteaware':101.04,'fixed':103.30},
]

def read_json(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None

def records(path):
    try:
        with path.open(newline='') as f:
            yield from csv.DictReader(f)
    except FileNotFoundError:
        return

def percentile(values, q=.95):
    if not values:
        return None
    a = sorted(values); index = (len(a)-1)*q
    lo, hi = math.floor(index), math.ceil(index)
    return a[lo] + (index-lo)*(a[hi]-a[lo])

def collect(root, encoding):
    server = read_json(root/'server.json')
    final = read_json(root/'gameplay_metrics.json') or {}
    players = {}
    def player(pid):
        return players.setdefault(pid, {'id':pid,'policy':'Waiting for policy','aoi':[],'rate':[],'latency':[],'fallbacks':0})
    for r in records(root/'decisions.csv'):
        try:
            pid=int(r['player']); t=int(r['tick'])/180; rate=int(r['rate']); latency=float(r['decision_ms']); fallback=int(r['fallback'])
            if not math.isfinite(latency): continue
        except (ValueError, TypeError, KeyError): continue
        p=player(pid); p['policy']=r['policy']; p['rate'].append([t,rate]); p['latency'].append([t,latency]); p['fallbacks']+=fallback
    ages={}
    for path in sorted(root.glob('client*.csv')):
        for r in records(path):
            try:
                pid=int(r['observer']); entity=int(r['player']); tick=int(r['sample_tick']); age=float(r['aoi_ms'])
                if pid==entity or tick<450 or not math.isfinite(age): continue
            except (ValueError, TypeError, KeyError): continue
            player(pid); ages.setdefault(pid,{})[tick]=age
    for pid, p in players.items():
        p['aoi']=[[t/180,a] for t,a in sorted(ages.get(pid,{}).items())]
    if server:
        encoding=server.get('encoding','legacy')
        for pid, info in server['players'].items():
            p=player(int(pid)); p['policy']=info['policy']; p['fallbacks']=info['fallback_decisions']; p['packets']=info['offered_packets']
    size=284 if encoding=='legacy' else 9+13*max(1,len(players))+28
    for pid,p in players.items():
        a=[v for _,v in p['aoi']]; d=[v for _,v in p['latency']]; rates=[v for _,v in p['rate']]
        p['mean_aoi']=statistics.mean(a) if a else None
        p['p95_aoi']=percentile(a); p['decision_p95']=percentile(d)
        p['bandwidth']=statistics.mean(rates)*size*8/1000 if rates else None
        p['bandwidth_basis']='Estimated from scheduled rates; excludes warm-up'
        if server:
            info=server['players'].get(str(pid),{})
            if 'offered_packets' in info:
                n=info.get('offered_wire_bytes',info['offered_packets']*size)
                p['bandwidth']=n*8/server['seconds']/1000
                p['bandwidth_basis']='Recorded offered bytes (or legacy packet accounting); includes warm-up'
            g=final.get(str(pid),{}) if isinstance(final,dict) else {}
            if g:
                p['mean_aoi']=g.get('mean_aoi_ms',p['mean_aoi']); p['p95_aoi']=g.get('p95_aoi_ms',p['p95_aoi']); p['decision_p95']=g.get('decision_p95_ms',p['decision_p95'])
    return {'name':root.name,'encoding':encoding,'complete':bool(server),'players':list(sorted(players.values(),key=lambda p:p['id']))}

def build():
    runs=[]
    for name in SELECTED:
        root=BASE/name
        if not (root/'server.json').exists():
            print('Skipping unavailable recorded run:',name); continue
        runs.append(collect(root,'legacy'))
    if not runs:
        raise SystemExit('No completed selected sessions found; run from the local PULSE repository.')
    (DOCS/'data.json').write_text(json.dumps({'runs':runs,'sizeaware':STAGE6G},allow_nan=False,separators=(',',':'))+'\n')
    print('Exported',len(runs),'recorded sessions to docs/data.json')

def serve(root,encoding,port):
    if root is None:
        candidates=[p for p in BASE.iterdir() if p.is_dir() and (p/'server.log').exists()]
        if not candidates: raise SystemExit('Launch an arena first.')
        root=max(candidates,key=lambda p:p.stat().st_mtime)
    if not root.is_dir(): raise SystemExit(f'Run not found: {root}')
    class Handler(SimpleHTTPRequestHandler):
        def do_GET(self):
            if urlsplit(self.path).path=='/data.json':
                try:
                    body=json.dumps({'runs':[collect(root,encoding)],'sizeaware':STAGE6G},allow_nan=False).encode()
                except (OSError,ValueError) as e:
                    self.send_error(503,'Telemetry temporarily unavailable'); return
                self.send_response(200); self.send_header('Content-Type','application/json'); self.send_header('Cache-Control','no-store'); self.send_header('Content-Length',str(len(body))); self.end_headers(); self.wfile.write(body)
            else: super().do_GET()
        def log_message(self,*args): pass
    print(f'PULSE observatory: http://127.0.0.1:{port}/?live=1\nRun: {root.name} ({encoding})',flush=True)
    with ThreadingHTTPServer(('127.0.0.1',port),partial(Handler,directory=str(DOCS.resolve()))) as http:
        try: http.serve_forever()
        except KeyboardInterrupt: pass

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--build',action='store_true'); p.add_argument('--root',type=Path); p.add_argument('--encoding',choices=('legacy','compact'),default='legacy'); p.add_argument('--port',type=int,default=8765); a=p.parse_args()
    if a.build: build()
    else: serve(a.root,a.encoding,a.port)
