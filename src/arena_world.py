import math

from src.control_network import DT, HZ

WIDTH = 12.0
HEIGHT = 8.0
SPEED = 3.0


def clamp(value, low, high):

    return max(low, min(high, value))


def move(state, direction):

    x, y, _, _ = state
    dx, dy = direction

    magnitude = max(
        1.0, math.hypot(dx, dy)
    )

    vx = SPEED * dx / magnitude
    vy = SPEED * dy / magnitude

    nx = clamp(x + vx*DT, 0, WIDTH)
    ny = clamp(y + vy*DT, 0, HEIGHT)

    return (
        nx,
        ny,
        (nx-x)/DT,
        (ny-y)/DT
    )


def estimate(state, source_tick, now_tick):

    x, y, vx, vy = state

    elapsed = clamp(
        (now_tick-source_tick)/HZ,
        0,
        .25
    )

    return (
        clamp(x + vx*elapsed, 0, WIDTH),
        clamp(y + vy*elapsed, 0, HEIGHT)
    )


def bot_direction(player, tick):

    directions = [
        (1, 0),
        (0, 1),
        (-1, 0),
        (0, -1),
        (1, -1),
        (-1, 1),
    ]

    index = (
        tick//HZ + player*2
    ) % len(directions)

    return directions[index]
