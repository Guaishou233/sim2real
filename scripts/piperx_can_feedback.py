"""Read fresh Piper-X joint and gripper feedback on a Linux SocketCAN host."""

import json
from pathlib import Path
import selectors
import socket
import struct
import sys
import time
from contextlib import ExitStack


FRAME_IDS = (0x2A5, 0x2A6, 0x2A7, 0x2A8)
FILTERS = b"".join(struct.pack("=II", ident, socket.CAN_SFF_MASK | socket.CAN_EFF_FLAG
                               | socket.CAN_RTR_FLAG) for ident in FRAME_IDS)


def serial_for(interface):
    path = interface / "device" / ".." / "serial"
    return path.read_text().strip() if path.is_file() else None


def read_pair(interfaces, serials):
    # Open on request so a queued frame from an earlier request cannot be replayed.
    samples = [{}, {}]
    with ExitStack() as cleanup:
        selector = cleanup.enter_context(selectors.DefaultSelector())
        for index, (interface, serial) in enumerate(zip(interfaces, serials)):
            bus = cleanup.enter_context(socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW))
            bus.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER, FILTERS)
            bus.bind((interface.name,))
            if serial_for(interface) != serial:
                raise RuntimeError(f"USB-CAN adapter changed on {interface.name}")
            selector.register(bus, selectors.EVENT_READ, index)
        deadline = time.monotonic() + 0.12
        while not all(len(parts) == len(FRAME_IDS) for parts in samples):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            for key, _ in selector.select(remaining):
                ident, size, data = struct.unpack("=IB3x8s", key.fileobj.recv(16))
                if size == 8 and ident in FRAME_IDS:
                    samples[key.data][ident] = data
    result = []
    for parts in samples:
        joints = [v / 1000 for ident in FRAME_IDS[:3] for v in struct.unpack(">ii", parts[ident])]
        width_mm = struct.unpack_from(">i", parts[0x2A8])[0] / 1000
        result.append([joints, width_mm])
    return result


def main():
    serials = sys.argv[1:]
    if len(serials) != 2 or len(set(serials)) != 2:
        raise ValueError("Expected distinct left and right USB-CAN serials")
    by_serial = {serial_for(p): p for p in Path("/sys/class/net").iterdir()}
    if any(serial not in by_serial for serial in serials):
        raise RuntimeError("Missing Piper-X leader USB-CAN adapter")
    interfaces = [by_serial[serial] for serial in serials]
    print("Piper-X left/right CAN: " + ", ".join(p.name for p in interfaces), file=sys.stderr)
    for _ in sys.stdin:
        print(json.dumps(read_pair(interfaces, serials)), flush=True)


if __name__ == "__main__":
    main()
