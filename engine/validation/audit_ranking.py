"""Frozen-model comparison on new synthetic sessions; no model selection or fitting.
Run from repository root: python -m validation.audit_ranking
"""
import hashlib
import json
import random
import statistics
from pathlib import Path
from pulse_netcode.common import HZ
from pulse_netcode.motion import trajectory
from pulse_netcode.replication import ReplicationSession
from pulse_netcode.validate import run, trace

SEEDS = tuple(range(510101,510109))
BUDGETS = (180,360)
POLICIES = ('age','adaptive','error_only','learned')
SECONDS = 8


def error_factory(ids, config):
    # Same learned admission, age/ACK bonus, refresh and lifecycle handling;
    # replace predicted benefit with instantaneous position error (metres).
    session = ReplicationSession(ids, config)
    session.ranker = lambda features: features[0]
    return session


def mean_ci(differences):
    rng = random.Random(10981)
    n = len(differences)
    boot = sorted(statistics.mean(rng.choices(differences,k=n)) for _ in range(10000))
    return [boot[249],boot[9749]]


def main():
    out = Path('validation/ranking_audit.json')
    model = Path('pulse_netcode/utility_model.json')
    report = {'status':'running','protocol':{'seeds':SEEDS,'budgets_kbps':BUDGETS,'seconds':SECONDS,'receivers':4,'entities':48,'policies':POLICIES,'primary_metric':'penalized_mae_cm','secondary_metrics':['mean_error_cm','p95_error_cm','coverage_pct','total_kbps','wall_seconds'],'analysis_unit':'paired seed','model_sha256':hashlib.sha256(model.read_bytes()).hexdigest(),'model_frozen':True,'network':'existing synthetic matched per-tick impairment and externally imposed budget collapse; no real congestion-controller comparison','error_only':'same admission and learned scoring bonus; instantaneous position error replaces ML prediction','ci':'descriptive paired seed bootstrap percentile, 10000 resamples; small sample, not confirmatory'},'rows':[]}
    def save():
        tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(report,indent=2,allow_nan=False));tmp.replace(out)
    save()
    ids=tuple(range(100,104))
    for seed in SEEDS:
        w=trajectory(seed,SECONDS*HZ,48); net=trace(seed,len(w),ids)
        for budget in BUDGETS:
            for policy in POLICIES:
                if policy=='error_only':
                    row=run(w,net,ids,'learned',budget,session_factory=error_factory)
                else:
                    row=run(w,net,ids,policy,budget)
                row.update(policy=policy,seed=seed,total_kbps=row['forward_kbps']+row['ack_kbps'])
                report['rows'].append(row)
                print(seed,budget,policy,round(row['penalized_mae_cm'],3),round(row['total_kbps'],3),flush=True)
        save()
    report['summary']=[];report['paired_learned_vs']=[]
    metrics=('mean_error_cm','penalized_mae_cm','p95_error_cm','coverage_pct','forward_kbps','ack_kbps','total_kbps','wall_seconds')
    for budget in BUDGETS:
        rows={(r['seed'],r['policy']):r for r in report['rows'] if r['budget_kbps']==budget}
        for policy in POLICIES:
            report['summary'].append({'budget_kbps':budget,'policy':policy,**{m:statistics.mean(rows[s,policy][m] for s in SEEDS) for m in metrics}})
        for baseline in POLICIES[:-1]:
            diff=[rows[s,baseline]['penalized_mae_cm']-rows[s,'learned']['penalized_mae_cm'] for s in SEEDS]
            report['paired_learned_vs'].append({'budget_kbps':budget,'baseline':baseline,'mean_gain_cm':statistics.mean(diff),'wins':sum(d>0 for d in diff),'ties':sum(d==0 for d in diff),'n':len(diff),'ci_cm':mean_ci(diff),'per_seed_gain_cm':diff,'total_kbps_difference':statistics.mean(rows[s,'learned']['total_kbps']-rows[s,baseline]['total_kbps'] for s in SEEDS)})
    report['status']='complete';save();print(json.dumps(report['summary'],indent=2));print(json.dumps(report['paired_learned_vs'],indent=2))

if __name__=='__main__': main()
