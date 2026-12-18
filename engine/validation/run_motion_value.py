"""Frozen paired motion-value evaluation and post-run conditional label audit."""
import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

from pulse_netcode.common import HZ
from pulse_netcode.validate import run
from validation.correction_value import AnalyticalSession, DEFAULT_DELAY, OFFSETS
from validation.coupled_workload import formation
from validation.motion_value import (
    MotionSession, ProbeSession, evaluate_probe, MAX_ACCEL, PERSISTENCE_S, HISTORY_TICKS,
)
from validation.run_factorial import MOTIONS as KNOWN_MOTIONS, PATHS, BUDGETS, IDS, SECONDS, interval

MOTIONS = {**KNOWN_MOTIONS,'formation':formation}
SEEDS = tuple(range(83101,83107))
POLICIES = ('adaptive','learned','analytic_fixed','motion')
MIN_GAIN = 3.
REQUIRED_NEW_CELLS = 2
MAX_REGRESSION = 3.
MAX_TAIL_REGRESSION = 3.


def trial(job):
    seed,motion,path,budget = job
    worlds = MOTIONS[motion](seed,SECONDS*HZ,48)
    net = PATHS[path](seed,len(worlds),IDS)
    result = []
    probes = []
    def capture(ids,cfg):
        session=ProbeSession(ids,cfg)
        probes.append(session)
        return session
    factories = {'adaptive':capture,
                 'analytic_fixed':lambda ids,cfg:AnalyticalSession(ids,cfg,feedback=False),
                 'motion':MotionSession}
    for policy in POLICIES:
        kwargs = {'session_factory':factories[policy]} if policy in factories else {}
        row = run(worlds,net,IDS,'adaptive' if kwargs else policy,budget,**kwargs)
        row.update(seed=seed,motion=motion,path=path,policy=policy,
                   total_kbps=row['forward_kbps']+row['ack_kbps'])
        if policy=='adaptive':
            row['probe']=evaluate_probe(probes[0].groups,worlds)
        result.append(row)
    return result


def summarize(rows):
    lookup={(r['seed'],r['motion'],r['path'],r['budget_kbps'],r['policy']):r for r in rows}
    expected={(s,m,p,b,c) for s in SEEDS for m in MOTIONS for p in PATHS for b in BUDGETS for c in POLICIES}
    if len(lookup)!=len(rows) or set(lookup)!=expected:
        raise ValueError('Incomplete or duplicate trials')
    summaries=[]; contrasts=[]; probes=[]; new_cells=0; safe=True
    metrics=('penalized_mae_cm','p95_error_cm','worst_receiver_mean_cm','coverage_pct','total_kbps')
    for m in MOTIONS:
        for p in PATHS:
            for b in BUDGETS:
                def group(c):
                    return [lookup[s,m,p,b,c] for s in SEEDS]
                motion=group('motion')
                for c in POLICIES:
                    summaries.append(dict(motion=m,path=p,budget=b,policy=c,
                        **{k:mean(r[k] for r in group(c)) for k in metrics}))
                both=True
                for c in POLICIES[:-1]:
                    base=group(c)
                    gains=[a['penalized_mae_cm']-z['penalized_mae_cm'] for a,z in zip(base,motion)]
                    gain=100*mean(gains)/mean(r['penalized_mae_cm'] for r in base)
                    traffic=100*(mean(r['total_kbps'] for r in motion)/mean(r['total_kbps'] for r in base)-1)
                    tail=100*(mean(r['p95_error_cm'] for r in motion)/mean(r['p95_error_cm'] for r in base)-1)
                    coverage=all(z['coverage_pct']>=a['coverage_pct'] for a,z in zip(base,motion))
                    passes=gain>=MIN_GAIN and traffic<=1 and tail<=MAX_TAIL_REGRESSION and coverage
                    contrasts.append(dict(motion=m,path=p,budget=b,base=c,gain_pct=gain,
                        gain_cm=mean(gains),ci95_cm=interval(gains),wins=sum(g>0 for g in gains),
                        paired_gains_cm=gains,traffic_change_pct=traffic,p95_change_pct=tail,
                        coverage_ok=coverage,passes=passes))
                    if c in ('adaptive','analytic_fixed'):
                        both &= passes
                    if c=='adaptive':
                        safe &= gain>=-MAX_REGRESSION and traffic<=1 and tail<=MAX_TAIL_REGRESSION and coverage
                if m=='formation':
                    new_cells += both
                pp=[r['probe'] for r in group('adaptive') if r['probe']['slots']]
                # equal weight per session; group/sample counts are descriptive,
                # not independent observations for uncertainty inference.
                probes.append(dict(motion=m,path=p,budget=b,sessions=len(pp),
                    groups=sum(r['groups'] for r in pp),slots=sum(r['slots'] for r in pp),
                    candidates=sum(r['candidates'] for r in pp),
                    regret_cm={c:mean(r['regret_cm'][c] for r in pp) for c in ('adaptive','analytic_fixed','motion')} if pp else None,
                    label_mae_cm={c:mean(r['label_mae_cm'][c] for r in pp) for c in ('analytic_fixed','motion')} if pp else None))
    return summaries,contrasts,probes,dict(new_family_cells_passed=new_cells,
        required=REQUIRED_NEW_CELLS,all_adaptive_safety_checks_pass=safe,
        threshold_met=new_cells>=REQUIRED_NEW_CELLS and safe)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--out',type=Path,default=Path('validation/motion_value_results.json'))
    a=parser.parse_args()
    if a.out.exists():
        parser.error('Choose a new output path; preserve existing results')
    report={'protocol':dict(seeds=SEEDS,seconds=SECONDS,receivers=len(IDS),entities=48,
        budgets=BUDGETS,motions=list(MOTIONS),paths=list(PATHS),policies=POLICIES,
        scope='Synthetic fixed roster and imposed budget collapse; no online pacer. New coupled-motion family, previously observed path families; no fitting.',
        estimate=dict(history_ticks=HISTORY_TICKS,max_acceleration=MAX_ACCEL,persistence_seconds=PERSISTENCE_S,
                      delay_ticks=DEFAULT_DELAY,horizon_offsets=OFFSETS),
        label='Conditional isolated gain at fixed 50ms delay. Post-run actual future positions. ACKed old state proxy, no intervening packets; not full closed-loop reward.',
        probe='Adaptive contended ordinary candidates; at most one group/peer/18 ticks after warmup, same actual available slots; skip horizons beyond trial and absent entity. Average regret cm per selected slot. Unit=session.',
        decision='Explore promotion only if motion beats both Adaptive and fixed CV by >=3% in >=2/4 formation cells; all 12 cells vs Adaptive no >3% MAE or P95 regression, no >1% traffic or coverage regression. No automatic production promotion.',
        model_sha256=hashlib.sha256(Path('pulse_netcode/utility_model.json').read_bytes()).hexdigest(),
        ci='Descriptive paired seed bootstrap, 6 seeds; no multiple-comparison adjustment.'),
        'status':'running','rows':[]}
    jobs=[(s,m,p,b) for s in SEEDS for m in MOTIONS for p in PATHS for b in BUDGETS]
    a.out.parent.mkdir(parents=True,exist_ok=True)
    def save():
        tmp=a.out.with_suffix('.tmp')
        tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        tmp.replace(a.out)
    save()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for ix,rr in enumerate(pool.map(trial,jobs),1):
            report['rows'].extend(rr)
            if ix%6==0:
                print(f'{ix}/{len(jobs)} paired groups complete',flush=True)
                save()
    report['summary'],report['contrasts'],report['probes'],report['decision']=summarize(report['rows'])
    report['status']='complete';save();print(report['decision'],flush=True)

if __name__=='__main__':
    main()
