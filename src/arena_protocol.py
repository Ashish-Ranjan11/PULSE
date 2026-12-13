import math
import struct

HELLO = b"PLH2"

WELCOME = struct.Struct("!4sBQI")
INPUT = struct.Struct("!4sIbb")
HEADER = struct.Struct("!4sIB")
ENTITY = struct.Struct("!Bffff")

PAYLOAD = 256
MAX_PLAYERS = 4


def encode_welcome(player, epoch_ns, end_tick):

    return WELCOME.pack(
        b"PLW2", player, epoch_ns, end_tick
    )


def decode_welcome(data):

    magic, player, epoch, end = WELCOME.unpack(data)

    if magic != b"PLW2":
        raise ValueError("Invalid welcome")

    return player, epoch, end


def encode_input(sequence, dx, dy):

    if dx not in (-1, 0, 1) or dy not in (-1, 0, 1):
        raise ValueError("Invalid movement")

    return INPUT.pack(
        b"PLI2", sequence, dx, dy
    )


def decode_input(data):

    magic, sequence, dx, dy = INPUT.unpack(data)

    if (
        magic != b"PLI2"
        or dx not in (-1, 0, 1)
        or dy not in (-1, 0, 1)
    ):
        raise ValueError("Invalid input")

    return sequence, dx, dy


def encode_world(tick, players, acks=None):

    if not 1 <= len(players) <= MAX_PLAYERS:
        raise ValueError("Invalid player count")

    data = HEADER.pack(
        b"PLS2", tick, len(players)
    )

    for player, state in sorted(players.items()):

        if not all(math.isfinite(v) for v in state):
            raise ValueError("Nonfinite state")

        data += ENTITY.pack(player, *state)

    if acks is not None:

        data = data.ljust(
            ACK_OFFSET, b"\x00"
        )

        data += ACK_BLOCK.pack(
            b"ACK2",
            *[
                int(acks.get(i, -1))
                for i in range(1, MAX_PLAYERS+1)
            ]
        )

    return data.ljust(PAYLOAD, b"\x00")


def decode_world(data):

    if len(data) != PAYLOAD:
        raise ValueError("Invalid snapshot size")

    magic, tick, count = HEADER.unpack_from(data)

    if magic != b"PLS2" or not 1 <= count <= MAX_PLAYERS:
        raise ValueError("Invalid snapshot")

    players = {}

    for i in range(count):

        player, *state = ENTITY.unpack_from(
            data,
            HEADER.size + i * ENTITY.size
        )

        if player in players:
            raise ValueError("Duplicate player")

        if not all(math.isfinite(v) for v in state):
            raise ValueError("Nonfinite state")

        players[player] = tuple(state)

    return tick, players


ACK_OFFSET = (
    HEADER.size
    + MAX_PLAYERS * ENTITY.size
)

ACK_BLOCK = struct.Struct("!4s4i")


def decode_world_acks(data):

    if len(data) != PAYLOAD:
        raise ValueError("Invalid snapshot size")

    magic, *values = ACK_BLOCK.unpack_from(
        data, ACK_OFFSET
    )

    if magic != b"ACK2":
        return {}

    return {
        i+1: value
        for i, value in enumerate(values)
        if value >= 0
    }
