import struct

PAYLOAD_BYTES = 256

SNAPSHOT = struct.Struct("!4sI4d")
REPORT = struct.Struct("!4sIiIII")


def encode_snapshot(tick, x, y, vx, vy):

    packet = SNAPSHOT.pack(
        b"PLS1",
        tick,
        x, y, vx, vy
    )

    return packet.ljust(
        PAYLOAD_BYTES, b"\x00"
    )


def decode_snapshot(packet):

    if len(packet) != PAYLOAD_BYTES:
        raise ValueError("Invalid snapshot size")

    magic, tick, x, y, vx, vy = (
        SNAPSHOT.unpack_from(packet)
    )

    if magic != b"PLS1":
        raise ValueError("Invalid snapshot header")

    return tick, x, y, vx, vy


def encode_report(
    tick, latest, received, stale, last_arrival
):

    return REPORT.pack(
        b"PLR1",
        tick,
        latest,
        received,
        stale,
        last_arrival
    )


def decode_report(packet):

    if len(packet) != REPORT.size:
        raise ValueError("Invalid report size")

    magic, *fields = REPORT.unpack(packet)

    if magic != b"PLR1":
        raise ValueError("Invalid report header")

    return tuple(fields)
