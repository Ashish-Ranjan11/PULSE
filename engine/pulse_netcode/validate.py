"""Accelerated matched-budget comparison; identical trajectories and path impairment schedules."""
import argparse,heapq,json,math,random,statistics,time
from pathlib import Path
from .common import HZ
from .motion import trajectory
from .replication import ReplicationSession,ReplicationConfig,ReplicationReceiver
from .pacing import AckBatcher,decode_ack_batch

def trace(seed,n,ids):
    r=random.Random(seed^0xa923); data={}; ack={}
    for k in range(n):
        bad=n//3<=k<n//2
        for i in ids:
            data[k,i]=(r.randrange(4,11)+(8 if bad else 0),r.random()<(.15 if bad else .015))
            ack[k,i]=(r.randrange(3,8),r.random()<.025)
    return data,ack

def run(worlds,network,ids,policy,budget,*,session_factory=ReplicationSession):
    s=session_factory(ids,ReplicationConfig(budget_kbps=budget,policy=policy))
    rec={i:ReplicationReceiver() for i in ids}; batches={i:AckBatcher() for i in ids}
    data,ack=network; events=[]; errors=[]; per={i:[] for i in ids}; missing=eligible=0; start=time.perf_counter(); n=len(worlds)
    for k,w in enumerate(worlds):
        now=k/HZ
        while events and events[0][0]<=k:
            _,typ,i,packet=heapq.heappop(events)
            if typ==0: batches[i].note(rec[i].receive(packet,k),now)
            else:
                for tick in decode_ack_batch(packet): s.acknowledge(i,tick)
        for i in ids:
            def send_ack(packet,i=i):
                delay,drop=ack[k,i]
                if not drop: heapq.heappush(events,(k+delay,1,i,packet))
                return len(packet)
            batches[i].flush(send_ack,now)
        def send(i,packet):
            delay,drop=data[k,i]
            if not drop: heapq.heappush(events,(k+delay,0,i,packet))
            return len(packet)
        factor=.28 if n//3<=k<n//2 else 1.
        s.step(w,send,budget_bytes=budget*1000/8/HZ*factor)
        if k>=HZ*2 and k%9==0:
            for i in ids:
                for j,state in w.items():
                    eligible+=1
                    if j not in rec[i].world: missing+=1; continue
                    x,y=rec[i].position(j,k); e=math.hypot(x-state[0],y-state[1]); errors.append(e); per[i].append(e)
    s.check(); assert errors
    errors.sort(); idx=math.ceil(.95*len(errors))-1; duration=n/HZ
    return {'policy':policy,'budget_kbps':budget,'forward_kbps':s.serialized*8/duration/1000,'ack_kbps':sum(b.wire_bytes for b in batches.values())*8/duration/1000,'mean_error_cm':100*statistics.mean(errors),'p95_error_cm':100*errors[idx],'worst_receiver_mean_cm':100*max(statistics.mean(v) for v in per.values()),'coverage_pct':100*(eligible-missing)/eligible,'missing_samples':missing,'samples':eligible,'penalized_mae_cm':100*(sum(errors)+5*missing)/eligible,'wall_seconds':time.perf_counter()-start,'packets':sum(p.packets for p in s.peers.values())}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,default=Path('validation/results.json')); p.add_argument('--seconds',type=int,default=8); a=p.parse_args()
    if not 5<=a.seconds<=60: p.error('seconds must be 5–60')
    ids=tuple(range(100,104)); rows=[]
    for seed in (3101,3102,3103,3104):
        w=trajectory(seed,a.seconds*HZ,48); net=trace(seed,len(w),ids)
        for budget in (180,360):
            for policy in ('age','adaptive','learned'):
                r=run(w,net,ids,policy,budget); r['seed']=seed; rows.append(r)
                print(seed,budget,policy,'BW',round(r['forward_kbps'],2),'MAE',round(r['mean_error_cm'],2),'P95',round(r['p95_error_cm'],2),'coverage',round(r['coverage_pct'],3),flush=True)
    summary=[]
    for budget in (180,360):
        for policy in ('age','adaptive','learned'):
            selected=[r for r in rows if r['budget_kbps']==budget and r['policy']==policy]
            summary.append({'budget_kbps':budget,'policy':policy,**{k:statistics.mean(r[k] for r in selected) for k in ('forward_kbps','ack_kbps','mean_error_cm','p95_error_cm','worst_receiver_mean_cm','coverage_pct','penalized_mae_cm')}})
    result={'method':'accelerated matched synthetic motion and per-tick per-receiver delay/loss; shared token budget; age baseline uses same wire, retry and lifecycle handling','seconds':a.seconds,'receivers':len(ids),'entities':48,'rows':rows,'summary':summary}
    a.out.parent.mkdir(parents=True,exist_ok=True); a.out.write_text(json.dumps(result,indent=2)); print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
