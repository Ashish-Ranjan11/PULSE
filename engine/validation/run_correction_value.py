"""Fixed exploratory protocol. Execute from repository root."""
import hashlib
import json
import statistics
from pathlib import Path
from pulse_netcode.common import HZ
from pulse_netcode.motion import trajectory
from pulse_netcode.validate import run, trace
from validation.correction_value import AnalyticalSession
from validation.independent_workload import stop_go, asymmetric_trace

SEEDS = (62101,62102,62103,62104)
BUDGETS = (180,360)
POLICIES = ('adaptive','learned','analytic_fixed','analytic_feedback')
SECONDS = 8


def main():
    ids = tuple(range(100,104))
    out = Path('validation/correction_value_results.json')
    report = {'protocol':{'seeds':SEEDS,'budgets':BUDGETS,'policies':POLICIES,
        'seconds':SECONDS,'entities':48,'receivers':4,'primary':'penalized_mae_cm',
        'workloads':['original_family','stop_go_asymmetric'],
        'model_sha256':hashlib.sha256(Path('pulse_netcode/utility_model.json').read_bytes()).hexdigest(),
        'horizon_ms':200,'delay_proxy':'last 16 successful ACK RTT/2; 50ms cold start; no path oracle',
        'acceptance':'exploratory: feedback must improve over fixed and adaptive in both workloads at both budgets, without >1% total traffic or worse coverage; otherwise do not promote',
        'scope':'simulated delivery, externally imposed forward budget collapse, fixed roster; no online pacing or real network claim'},'rows':[]}
    for workload, motion, path in [('original_family',trajectory,trace),('stop_go_asymmetric',stop_go,asymmetric_trace)]:
        for seed in SEEDS:
            worlds=motion(seed,SECONDS*HZ,48); network=path(seed,len(worlds),ids)
            for budget in BUDGETS:
                for policy in POLICIES:
                    kwargs={}
                    if policy.startswith('analytic'):
                        kwargs['session_factory']=lambda ids,cfg: AnalyticalSession(ids,cfg,feedback=policy=='analytic_feedback')
                    row=run(worlds,network,ids,policy if not kwargs else 'adaptive',budget,**kwargs)
                    row.update(policy=policy,seed=seed,workload=workload,total_kbps=row['forward_kbps']+row['ack_kbps'])
                    report['rows'].append(row)
                    print(workload,seed,budget,policy,round(row['penalized_mae_cm'],2),flush=True)
            out.write_text(json.dumps(report,indent=2,allow_nan=False))
    report['summary']=[]
    for workload in report['protocol']['workloads']:
        for budget in BUDGETS:
            for policy in POLICIES:
                subset=[r for r in report['rows'] if (r['workload'],r['budget_kbps'],r['policy'])==(workload,budget,policy)]
                report['summary'].append(dict(workload=workload,budget=budget,policy=policy,**{k:statistics.mean(r[k] for r in subset) for k in ('penalized_mae_cm','p95_error_cm','coverage_pct','total_kbps','wall_seconds')}))
    report['status']='complete';out.write_text(json.dumps(report,indent=2,allow_nan=False))
    for row in report['summary']: print(row)

if __name__=='__main__': main()
