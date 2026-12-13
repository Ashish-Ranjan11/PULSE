import math

from src.control_network import HZ


def world_state(tick):

    t = tick / HZ

    x = (
        3 * math.sin(.8*t)
        + .8 * math.sin(2.7*t)
    )

    y = (
        2 * math.cos(1.1*t)
        + .5 * math.sin(3.1*t)
    )

    vx = (
        2.4 * math.cos(.8*t)
        + 2.16 * math.cos(2.7*t)
    )

    vy = (
        -2.2 * math.sin(1.1*t)
        + 1.55 * math.cos(3.1*t)
    )

    return x, y, vx, vy


def reconstruction_errors(snapshot, tick):

    generated, x, y, vx, vy = snapshot

    actual_x, actual_y, _, _ = (
        world_state(tick)
    )

    elapsed = (
        tick-generated
    ) / HZ

    hold = math.hypot(
        actual_x-x,
        actual_y-y
    )

    dead_reckoning = math.hypot(
        actual_x-(x+vx*elapsed),
        actual_y-(y+vy*elapsed)
    )

    return hold, dead_reckoning
