import math
import struct

from src.arena_protocol import (
    MAX_PLAYERS,
    encode_world,
    decode_world,
    decode_world_acks,
)

from src.arena_world import WIDTH, HEIGHT


MAGIC = b"PLC2"

HEADER = struct.Struct("!4sIB")
ENTITY = struct.Struct("!BHHhhi")

SCALE = 1000
IP_UDP_OVERHEAD = 28


def quantize(value, low, high):

    if not math.isfinite(value):
        raise ValueError("Nonfinite state")

    result = round(value * SCALE)

    if not low <= result <= high:
        raise ValueError("Quantization overflow")

    return result


def encode_compact(tick, players, acks=None):

    if not 1 <= len(players) <= MAX_PLAYERS:
        raise ValueError("Invalid player count")

    acks = acks or {}

    packet = HEADER.pack(
        MAGIC, tick, len(players)
    )

    for player, state in sorted(players.items()):

        if not 1 <= player <= MAX_PLAYERS:
            raise ValueError("Invalid player ID")

        x, y, vx, vy = state

        packet += ENTITY.pack(
            player,
            quantize(x, 0, round(WIDTH*SCALE)),
            quantize(y, 0, round(HEIGHT*SCALE)),
            quantize(vx, -32768, 32767),
            quantize(vy, -32768, 32767),
            int(acks.get(player, -1))
        )

    return packet


def decode_compact(packet):

    if len(packet) < HEADER.size:
        raise ValueError("Truncated header")

    magic, tick, count = HEADER.unpack_from(packet)

    if magic != MAGIC:
        raise ValueError("Invalid compact header")

    if not 1 <= count <= MAX_PLAYERS:
        raise ValueError("Invalid player count")

    expected = HEADER.size + count*ENTITY.size

    if len(packet) != expected:
        raise ValueError("Invalid compact size")

    players = {}
    acks = {}

    for i in range(count):

        player, x, y, vx, vy, ack = (
            ENTITY.unpack_from(
                packet,
                HEADER.size + i*ENTITY.size
            )
        )

        if (
            player in players
            or not 1 <= player <= MAX_PLAYERS
            or x > round(WIDTH*SCALE)
            or y > round(HEIGHT*SCALE)
            or ack < -1
        ):
            raise ValueError("Invalid entity")

        players[player] = (
            x/SCALE,
            y/SCALE,
            vx/SCALE,
            vy/SCALE
        )

        if ack >= 0:
            acks[player] = ack

    return tick, players, acks


def encode_snapshot_for(
    encoding, tick, players, acks
):

    if encoding == "legacy":
        return encode_world(tick, players, acks)

    if encoding == "compact":
        return encode_compact(tick, players, acks)

    raise ValueError("Unknown encoding")


def decode_arena_snapshot(packet):

    if packet[:4] == MAGIC:
        return decode_compact(packet)

    tick, players = decode_world(packet)

    return (
        tick,
        players,
        decode_world_acks(packet)
    )


def wire_size(packet):

    return len(packet) + IP_UDP_OVERHEAD
