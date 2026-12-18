"""Paired diagnostic: does this ranker benefit from perfect one-way delay?"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
from statistics import mean

from pulse_netcode.common import HZ
from pulse_netcode.validate import run
from validation.correction_value import AnalyticalSession
from validation.delay_oracle import OracleDelaySession
from validation.run_factorial import MOTIONS, PATHS, BUDGETS, IDS, SECONDS, interval

SEEDS = tuple(range(82001, 82005))
POLICIES = ('adaptive', 'analytic_fixed', 'analytic_feedback', 'oracle_delay')
MIN_GAIN_PCT = 3.
MIN_CELLS = 6


def trial(job):
    seed, motion, path, budget = job
    worlds = MOTIONS[motion](seed, SECONDS * HZ, 48)
    network = PATHS[path](seed, len(worlds), IDS)
    factories = {
        'analytic_fixed': lambda ids, cfg: AnalyticalSession(ids, cfg, feedback=False),
        'analytic_feedback': lambda ids, cfg: AnalyticalSession(ids, cfg, feedback=True),
        'oracle_delay': lambda ids, cfg: OracleDelaySession(ids, cfg, network[0]),
    }
    results = []
    for policy in POLICIES:
        kwargs = {'session_factory': factories[policy]} if policy in factories else {}
        row = run(worlds, network, IDS, 'adaptive', budget, **kwargs)
        row.update(seed=seed, motion=motion, path=path, policy=policy,
                   total_kbps=row['forward_kbps'] + row['ack_kbps'])
        results.append(row)
    return results


def summarize(rows):
    keys = {(r['seed'],r['motion'],r['path'],r['budget_kbps'],r['policy']):r for r in rows}
    if len(keys) != len(rows) or len(keys) != len(SEEDS)*len(MOTIONS)*len(PATHS)*len(BUDGETS)*len(POLICIES):
        raise ValueError('Incomplete or duplicate trials')
    summaries = []
    comparisons = []
    for m in MOTIONS:
        for p in PATHS:
            for b in BUDGETS:
                def group(policy):
                    return [keys[s,m,p,b,policy] for s in SEEDS]
                for policy in POLICIES:
                    rr = group(policy)
                    metrics = ('penalized_mae_cm','p95_error_cm','worst_receiver_mean_cm','coverage_pct','forward_kbps','ack_kbps','total_kbps')
                    summaries.append(dict(motion=m,path=p,budget=b,policy=policy,
                                          **{k:mean(r[k] for r in rr) for k in metrics}))
                oracle = group('oracle_delay')
                for baseline in POLICIES[:-1]:
                    ref = group(baseline)
                    gains = [r['penalized_mae_cm']-o['penalized_mae_cm'] for r,o in zip(ref,oracle)]
                    reduction = mean(gains)/mean(r['penalized_mae_cm'] for r in ref)*100
                    traffic = 100*(mean(r['total_kbps'] for r in oracle)/mean(r['total_kbps'] for r in ref)-1)
                    coverage_ok = all(o['coverage_pct']>=r['coverage_pct'] for r,o in zip(ref,oracle))
                    comparisons.append(dict(motion=m,path=p,budget=b,baseline=baseline,
                        gain_cm=mean(gains),gain_pct=reduction,ci95_cm=interval(gains),
                        paired_gains_cm=gains,wins=sum(g>0 for g in gains),
                        total_traffic_change_pct=traffic,coverage_ok=coverage_ok,
                        meets_threshold=reduction>=MIN_GAIN_PCT and coverage_ok and traffic<=1))
    passing = 0
    for m in MOTIONS:
        for p in PATHS:
            for b in BUDGETS:
                relevant = [r for r in comparisons if (r['motion'],r['path'],r['budget'])==(m,p,b)
                            and r['baseline'] in ('analytic_fixed','analytic_feedback')]
                passing += all(r['meets_threshold'] for r in relevant)
    return summaries, comparisons, dict(passing_cells=passing,required_cells=MIN_CELLS,
        threshold_met=passing>=MIN_CELLS)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--out',type=Path,default=Path('validation/delay_oracle_results.json'))
    a=parser.parse_args()
    if a.out.exists():
        parser.error('Choose a new output path; preserve existing evidence')
    jobs=[(s,m,p,b) for s in SEEDS for m in MOTIONS for p in PATHS for b in BUDGETS]
    report={'protocol':dict(seeds=SEEDS,seconds=SECONDS,receivers=len(IDS),entities=48,
        budgets=BUDGETS,policies=POLICIES,motions=list(MOTIONS),paths=list(PATHS),
        model_sha256=hashlib.sha256(Path('pulse_netcode/utility_model.json').read_bytes()).hexdigest(),
        scope='Synthetic fixed roster, externally imposed shared budget collapse; no online pacer; observed workload families, fresh seeds.',
        oracle='Uses current scheduled forward delay only, never drop flag or future position. Noncausal diagnostic, not an upper bound.',
        decision='Explore expensive delay instrumentation only if conditional oracle improves >=3% over both fixed and feedback analytic rankers in >=6/8 cells, no coverage decrease, <=1% aggregate total traffic increase. Threshold exploratory; not a product promotion rule.',
        primary='penalized_mae_cm',ci='Descriptive paired seed bootstrap, 4 seeds; no multiplicity adjustment.'),
        'status':'running','rows':[]}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    def save():
        tmp=a.out.with_suffix('.tmp')
        tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        tmp.replace(a.out)
    save()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for j,rr in enumerate(pool.map(trial,jobs),1):
            report['rows'].extend(rr)
            if j%4==0:
                print(f'{j}/{len(jobs)} paired groups complete',flush=True)
                save()
    report['summary'],report['comparisons'],report['decision']=summarize(report['rows'])
    report['status']='complete'
    save()
    print(report['decision'],flush=True)

if __name__=='__main__':
    main()
