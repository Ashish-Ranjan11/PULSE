from src.control_network import Network

from src.compact_protocol import (
    HEADER, ENTITY, IP_UDP_OVERHEAD
)


def packet_size(players):

    if not 1 <= players <= 4:
        raise ValueError("Invalid player count")

    return (
        HEADER.size
        + players * ENTITY.size
        + IP_UDP_OVERHEAD
    )


class CompactNetwork(Network):

    wire_bytes = packet_size(2)
