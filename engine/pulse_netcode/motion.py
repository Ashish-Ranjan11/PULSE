"""Repeatable synthetic motion fixtures for validation; not an Internet trace."""
import math, random
from .common import HZ


def trajectory(seed, ticks, entities):
    rng=random.Random(seed)
    # Mixture of stationary, smooth curved motion and unpredictable turns.
    modes=[rng.choices(('still','curve','turn'),(3,3,4))[0] for _ in range(entities)]
    phase=[rng.uniform(0,6.28) for _ in modes]
    speed=[rng.uniform(1.,5.) for _ in modes]
    freq=[rng.uniform(.7,3.) for _ in modes]
    directions=[rng.uniform(0,6.28) for _ in modes]
    turn=[rng.randint(10,180) for _ in modes]
    pos=[[float(j*3),float(j%9)] for j in range(entities)]
    result=[]
    for k in range(ticks):
        w={}
        for j,mode in enumerate(modes):
            t=k/HZ
            if mode=='still': vx=vy=0.
            elif mode=='curve':
                vx=speed[j]*math.cos(freq[j]*t+phase[j]); vy=speed[j]*math.sin(freq[j]*t+phase[j])
            else:
                if k==turn[j]:
                    directions[j]+=rng.uniform(-2.7,2.7); turn[j]+=rng.randint(12,145)
                vx=speed[j]*math.cos(directions[j]); vy=speed[j]*math.sin(directions[j])
            if k: pos[j][0]+=vx/HZ; pos[j][1]+=vy/HZ
            w[j+1]=(pos[j][0],pos[j][1],vx,vy)
        result.append(w)
    return result
