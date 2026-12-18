"""Synthetic leader/follower motion: a new, untuned evaluation family."""
import math
import random
from pulse_netcode.common import HZ


def limited(x, y, maximum):
    scale = min(1., maximum / max(math.hypot(x,y),1e-12))
    return x*scale,y*scale


def formation(seed, ticks, entities):
    """Groups of four; moving leaders, damped followers, redirections/stops.

    All steering decisions use states at the preceding tick. This is a
    synthetic interacting workload, not a trace from a production game.
    """
    rng = random.Random(seed ^ 0xAF71)
    pos = [[12.*(j//4), 1.5*(j%4)] for j in range(entities)]
    vel = [(0.,0.) for _ in pos]
    groups = (entities+3)//4
    phases = [rng.uniform(0,2*math.pi) for _ in range(groups)]
    turn_rates = [rng.uniform(.6,2.4) for _ in range(groups)]
    speeds = [rng.uniform(3,7) for _ in range(groups)]
    durations = [rng.uniform(1.2,2.5) for _ in range(groups)]
    worlds = []
    for k in range(ticks):
        t = k/HZ
        next_vel = []
        for j,(x,y) in enumerate(pos):
            g = j//4; leader = 4*g
            vx,vy = vel[j]
            if j == leader:
                theta = phases[g] + turn_rates[g]*t + .55*math.sin(2*t+phases[g])
                speed = speeds[g]*(.15 if int((t+.2*g)/durations[g])%3==1 else 1.)
                tx,ty = speed*math.cos(theta),speed*math.sin(theta)
                ax,ay = 8*(tx-vx),8*(ty-vy)
            else:
                lx,ly = pos[leader]
                lvx,lvy = vel[leader]
                angle = phases[g] + 2*math.pi*(j%4)/3
                tx,ty = lx+1.5*math.cos(angle),ly+1.5*math.sin(angle)
                ax,ay = 8*(tx-x)+4*(lvx-vx),8*(ty-y)+4*(lvy-vy)
            ax,ay = limited(ax,ay,22.)
            next_vel.append(limited(vx+ax/HZ,vy+ay/HZ,9.))
        vel = next_vel
        for j,(vx,vy) in enumerate(vel):
            pos[j][0] += vx/HZ; pos[j][1] += vy/HZ
        worlds.append({j+1:(*pos[j],*vel[j]) for j in range(entities)})
    return worlds
