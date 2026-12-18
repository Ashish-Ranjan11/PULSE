"""Paired motion/path factorial experiment. No production changes."""
import argparse, hashlib, json, random, statistics as st
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from pulse_netcode.common import HZ
from pulse_netcode.motion import trajectory
from pulse_netcode.validate import run, trace
from validation.correction_value import AnalyticalSession, OFFSETS, DEFAULT_DELAY
from validation.independent_workload import stop_go, asymmetric_trace

SEEDS = tuple(range(71301, 71309))
BUDGETS = (180, 360)
POLICIES = ('adaptive', 'learned', 'analytic_fixed', 'analytic_feedback')
MOTIONS = {'original': trajectory, 'stop_go': stop_go}
PATHS = {'original': trace, 'asymmetric': asymmetric_trace}
IDS = tuple(range(100,104))
SECONDS = 8


def delay_scores(delays, actual):
    """Mean-delay absolute error and CDF Brier score, conditional on delivery."""
    return (abs(st.mean(delays)-actual)*1000/HZ,
            st.mean((sum(d <= h for d in delays)/len(delays) - (actual <= h))**2 for h in OFFSETS))


class DelayDiagnostic(AnalyticalSession):
    def __init__(self, ids, cfg, data):
        super().__init__(ids, cfg, feedback=True)
        self._diagnostic_data = data
        self.observed = {i: [] for i in ids}
        self.dropped = dict.fromkeys(ids, 0)
        self.cold = dict.fromkeys(ids, 0)

    def step(self, world, send, **kwargs):
        def observed_send(i, packet):
            # Post-selection observation only; trace is never used to rank.
            result = send(i, packet)
            if result is not None and result != len(packet):
                return result
            actual, drop = self._diagnostic_data[self.tick, i]
            if drop:
                self.dropped[i] += 1
            else:
                samples = tuple(self.delays[i])
                self.cold[i] += not samples
                delays = samples or (DEFAULT_DELAY,)
                self.observed[i].append((*delay_scores(delays, actual), *delay_scores((DEFAULT_DELAY,), actual), (st.mean(delays)-actual)*1000/HZ))
            return result
        return super().step(world, observed_send, **kwargs)

    def diagnostics(self):
        names = ('feedback_delay_mae_ms','feedback_brier','fixed_delay_mae_ms','fixed_brier','feedback_bias_ms')
        return [dict(receiver=i, delivered=len(rows), dropped=self.dropped[i], cold_start=self.cold[i], **{key:st.mean(r[j] for r in rows) if rows else None for j,key in enumerate(names)}) for i,rows in self.observed.items()]


def trial(job):
    seed,motion,path,budget = job
    worlds = MOTIONS[motion](seed, SECONDS*HZ, 48)
    network = PATHS[path](seed, len(worlds), IDS)
    results = []
    for policy in POLICIES:
        session = []
        kwargs = {}
        if policy == 'analytic_feedback':
            def factory(ids,cfg):
                s=DelayDiagnostic(ids,cfg,network[0]); session.append(s); return s
            kwargs['session_factory']=factory
        elif policy == 'analytic_fixed':
            kwargs['session_factory']=lambda ids,cfg: AnalyticalSession(ids,cfg,feedback=False)
        row=run(worlds,network,IDS,'adaptive' if kwargs else policy,budget,**kwargs)
        row.update(seed=seed,motion=motion,path=path,policy=policy,total_kbps=row['forward_kbps']+row['ack_kbps'])
        if session:
            row['delay_diagnostics']=session[0].diagnostics()
            assert sum(d['delivered']+d['dropped'] for d in row['delay_diagnostics'])==row['packets']
        results.append(row)
    return results


def interval(values):
    rng=random.Random(20261215)
    means=sorted(st.mean(rng.choices(values,k=len(values))) for _ in range(5000))
    return [means[125],means[4874]]


def summarize(rows):
    by={(r['seed'],r['motion'],r['path'],r['budget_kbps'],r['policy']):r for r in rows}
    if len(by)!=len(rows): raise ValueError('Duplicate trial')
    summary=[]; contrasts=[]; effects=[]
    metrics=('penalized_mae_cm','p95_error_cm','coverage_pct','total_kbps','worst_receiver_mean_cm')
    def gain(seed,motion,path,budget,base,alt):
        return by[seed,motion,path,budget,base]['penalized_mae_cm']-by[seed,motion,path,budget,alt]['penalized_mae_cm']
    for m in MOTIONS:
        for p in PATHS:
            for b in BUDGETS:
                for policy in POLICIES:
                    rr=[by[s,m,p,b,policy] for s in SEEDS]
                    summary.append(dict(motion=m,path=p,budget=b,policy=policy,**{k:st.mean(r[k] for r in rr) for k in metrics}))
                for base,alt in [('analytic_fixed','analytic_feedback'),('adaptive','analytic_feedback'),('adaptive','learned')]:
                    g=[gain(s,m,p,b,base,alt) for s in SEEDS]
                    ratios=[by[s,m,p,b,alt]['total_kbps']/by[s,m,p,b,base]['total_kbps']-1 for s in SEEDS]
                    contrasts.append(dict(motion=m,path=p,budget=b,base=base,alternative=alt,gain_cm=st.mean(g),ci95_cm=interval(g),wins=sum(x>0 for x in g),paired_gains_cm=g,mean_total_traffic_change_pct=100*st.mean(ratios),max_total_traffic_change_pct=100*max(ratios)))
    for b in BUDGETS:
        for base,alt in [('analytic_fixed','analytic_feedback'),('adaptive','learned')]:
            g=lambda s,m,p:gain(s,m,p,b,base,alt)
            vals={'motion':[(g(s,'stop_go','original')+g(s,'stop_go','asymmetric')-g(s,'original','original')-g(s,'original','asymmetric'))/2 for s in SEEDS], 'path':[(g(s,'original','asymmetric')+g(s,'stop_go','asymmetric')-g(s,'original','original')-g(s,'stop_go','original'))/2 for s in SEEDS], 'interaction':[g(s,'stop_go','asymmetric')-g(s,'stop_go','original')-g(s,'original','asymmetric')+g(s,'original','original') for s in SEEDS]}
            for effect,v in vals.items(): effects.append(dict(budget=b,base=base,alternative=alt,effect=effect,cm=st.mean(v),ci95_cm=interval(v)))
    return summary,contrasts,effects


def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);p.add_argument('--out',type=Path,default=Path('validation/factorial_results.json'));a=p.parse_args()
    jobs=[(s,m,p,b) for s in SEEDS for m in MOTIONS for p in PATHS for b in BUDGETS]
    report={'protocol':{'seeds':SEEDS,'seconds':SECONDS,'receivers':len(IDS),'entities':48,'budgets':BUDGETS,'motion':list(MOTIONS),'path':list(PATHS),'policies':POLICIES,'primary':'penalized_mae_cm; secondary P95, total traffic, coverage','model_sha256':hashlib.sha256(Path('pulse_netcode/utility_model.json').read_bytes()).hexdigest(),'scope':'synthetic fixed roster; both paths share same imposed 28% budget collapse; no online feedback pacing; families previously observed, fresh seeds only','decision':'retain Adaptive unless feedback beats fixed and Adaptive in every cell, coverage not reduced and mean total traffic increase <=1%; exploratory not confirmatory','diagnostics':'feedback-selected packets only; scheduled successful forward deliveries including beyond final tick; no dropped packets in scores; no path oracle in ranking'},'rows':[]}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for ix,rr in enumerate(pool.map(trial,jobs),1):
            report['rows'].extend(rr)
            if ix%8==0:
                print(f'{ix}/{len(jobs)} matched groups',flush=True);a.out.write_text(json.dumps(report,indent=2,allow_nan=False))
    report['summary'],report['contrasts'],report['factorial_effects']=summarize(report['rows']);report['status']='complete'
    a.out.write_text(json.dumps(report,indent=2,allow_nan=False));print('complete',len(report['rows']))

if __name__=='__main__':main()
