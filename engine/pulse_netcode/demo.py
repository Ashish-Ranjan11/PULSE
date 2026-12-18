"""Real-time localhost UDP feedback demonstration; path impairment is modeled."""
import argparse, heapq, json, math, socket, time
from contextlib import ExitStack
from pulse_netcode.replication import ReplicationReceiver, ReplicationConfig, MAX_ACTIVE, OVERHEAD
from pulse_netcode.pacing import FeedbackSession, PacingConfig, AckBatcher
from pulse_netcode.common import HZ


def main():
    p=argparse.ArgumentParser(); p.add_argument('--receivers',type=int,default=4); p.add_argument('--entities',type=int,default=60); p.add_argument('--seconds',type=int,default=9); p.add_argument('--initial-kbps',type=float,default=600); p.add_argument('--policy',choices=('age','adaptive','learned'),default='adaptive'); a=p.parse_args()
    if not 1<=a.receivers<=8 or not 4<=a.entities<=MAX_ACTIVE or not 6<=a.seconds<=60: p.error('Invalid demo dimensions')
    ids=tuple(range(100,100+a.receivers)); session=FeedbackSession(ids,PacingConfig(initial_kbps=a.initial_kbps),ReplicationConfig(policy=a.policy)); rec={i:ReplicationReceiver() for i in ids}; batch={i:AckBatcher() for i in ids}
    events=[]; serial_end=0.; drops=delivered=0; path_sent=0; phases=[{'phase':name,'forward_bytes':0,'path_drops':0,'rate_samples':[]} for name in ('normal','constrained','recovery')]
    with ExitStack() as stack:
        server=stack.enter_context(socket.socket(socket.AF_INET,socket.SOCK_DGRAM)); server.bind(('127.0.0.1',0)); server.setblocking(False)
        clients={i:stack.enter_context(socket.socket(socket.AF_INET,socket.SOCK_DGRAM)) for i in ids}
        for sock in clients.values(): sock.bind(('127.0.0.1',0)); sock.setblocking(False)
        by_addr={sock.getsockname():i for i,sock in clients.items()}; epoch=time.monotonic(); end=a.seconds*HZ
        def drain(sock):
            while True:
                try: yield sock.recvfrom(2048)
                except BlockingIOError: break
        for k in range(end):
            target=epoch+k/HZ; remaining=target-time.monotonic()
            if remaining>0: time.sleep(remaining)
            now=time.monotonic()-epoch
            phase=min(2,int(3*k/end)); current=phases[phase]; capacity=(1100,220,1100)[phase]*1000/8
            # A finite queue + propagation delay. Neither value enters FeedbackSession.
            def send(i,packet):
                nonlocal serial_end,drops,path_sent
                wire=len(packet)+OVERHEAD; current['forward_bytes']+=wire
                finish=max(now,serial_end)+wire/capacity
                if finish-now>.09:
                    drops+=1; current['path_drops']+=1; return len(packet)
                serial_end=finish; heapq.heappush(events,(finish+.025,i,packet)); path_sent+=1
                return len(packet)
            while events and events[0][0]<=now:
                _,i,packet=heapq.heappop(events); server.sendto(packet,clients[i].getsockname()); delivered+=1
            for i,sock in clients.items():
                for packet,addr in drain(sock):
                    if addr==server.getsockname(): batch[i].note(rec[i].receive(packet,k),now)
                batch[i].flush(lambda packet,sock=sock:sock.sendto(packet,server.getsockname()),now)
            for packet,addr in drain(server):
                if addr in by_addr: session.acknowledge(by_addr[addr],packet,now)
            t=k/HZ; world={j:(j*2+3*math.sin(t*4+j),math.cos(t*3+j),12*math.cos(t*4+j),-3*math.sin(t*3+j)) for j in range(1,a.entities+1)}
            if k>=HZ: world.pop(a.entities)
            if k>=2*HZ: world[999999]=(-100.,12.,0.,0.)
            session.step(world,send,now=now); current['rate_samples'].append(session.rate_kbps)
        session.check()
        for row in phases:
            rates=row.pop('rate_samples'); row.update({'mean_pacing_kbps':sum(rates)/len(rates),'end_pacing_kbps':rates[-1]})
        m=session.metrics(); history=m.pop('history'); m.update({'policy':a.policy,'seconds':a.seconds,'elapsed_seconds':time.monotonic()-epoch,'phases':phases,'rate_history':history,'emulated_path_drops':drops,'emulated_path_pending':len(events),'udp_data_submitted':delivered,'forward_kbps':session.engine.serialized*8/a.seconds/1000,'reverse_ack_kbps':sum(b.wire_bytes for b in batch.values())*8/a.seconds/1000,'unbatched_ack_estimate_kbps':sum(b.sent_ticks for b in batch.values())*36*8/a.seconds/1000,'ack_batches_sent':sum(b.sent_batches for b in batch.values()),'ack_ticks_sent':sum(b.sent_ticks for b in batch.values()),'receiver_entity_counts':{i:len(r.world) for i,r in rec.items()},'entity_lifecycle_verified':all(set(r.world)==set(world) for r in rec.values())})
        assert sum(p.packets for p in session.engine.peers.values())==drops+delivered+len(events)
        print(json.dumps(m,indent=2)); print('FEEDBACK PACING LOOPBACK COMPLETE')
if __name__=='__main__': main()
