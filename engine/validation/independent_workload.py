"""New synthetic stop/go motion and asymmetric burst-loss traces."""
import math
import random
from pulse_netcode.common import HZ


def stop_go(seed, ticks, entities):
    rng = random.Random(seed ^ 0x41B3)
    pos = [[rng.uniform(-40,40),rng.uniform(-40,40)] for _ in range(entities)]
    velocities = [[0.,0.] for _ in pos]
    targets = [[0.,0.] for _ in pos]
    changes = [rng.randrange(1,HZ) for _ in pos]
    result = []
    for k in range(ticks):
        world = {}
        for j in range(entities):
            if j % 5 != 0 and k == changes[j]:
                direction = rng.uniform(-math.pi,math.pi)
                speed = rng.choice((0.,0.,2.,4.,7.))
                targets[j] = [speed*math.cos(direction),speed*math.sin(direction)]
                changes[j] += rng.randrange(18,150)
            vx,vy = velocities[j]
            dx,dy = targets[j][0]-vx,targets[j][1]-vy
            scale = min(1., (24/HZ)/max(math.hypot(dx,dy),1e-9))
            vx,vy = vx+scale*dx,vy+scale*dy
            velocities[j] = [vx,vy]
            pos[j][0] += vx/HZ; pos[j][1] += vy/HZ
            world[j+1] = (*pos[j],vx,vy)
        result.append(world)
    return result


def asymmetric_trace(seed,n,ids):
    rng = random.Random(seed ^ 0x8F13)
    data,ack = {},{}
    bad = dict.fromkeys(ids,False)
    for k in range(n):
        for index,i in enumerate(ids):
            bad[i] = rng.random() < (.94 if bad[i] else .008)
            data[k,i] = (4+index*5+rng.randrange(1,8)+(18 if bad[i] else 0),
                         rng.random() < (.35 if bad[i] else .02))
            ack[k,i] = (3+(3-index)*3+rng.randrange(1,6),rng.random()<.03)
    return data,ack
