"""Length-prefixed messages over a TCP ring: every node sends only to the next node."""
import json
import socket
import struct
import time

import torch

HEADER = struct.Struct("<BIIIdddQ")  # kind, visit, pos, tokens, delay_s, bytes_per_s, compute_s, payload bytes
DATA, REPORT, STOP, HELLO = range(4)


class Ring:
    def __init__(self, listen_port, next_host, next_port, timeout=300):
        server = socket.socket()
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(("0.0.0.0", listen_port))
        server.listen(1)
        server.settimeout(timeout)
        deadline = time.time() + timeout
        while True:
            try:
                self.out = socket.create_connection((next_host, next_port), timeout=5)
                break
            except OSError:
                if time.time() > deadline:
                    raise
                time.sleep(0.5)
        self.out.settimeout(None)
        self.inp, _ = server.accept()
        self.inp.settimeout(None)
        server.close()
        for s in (self.inp, self.out):
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def send(self, kind, visit=0, pos=0, tokens=0, delay=0.0, rate=0.0, compute=0.0, payload=b""):
        wait = delay + (len(payload) / rate if rate else 0.0)
        if wait:
            # One request has one message in flight, so holding it here equals link delay.
            until = time.perf_counter() + wait
            if wait > 0.002:
                time.sleep(wait - 0.001)
            while time.perf_counter() < until:
                pass
        self.out.sendall(HEADER.pack(kind, visit, pos, tokens, delay, rate, compute, len(payload)) + payload)

    def _read(self, n):
        buf = bytearray(n)
        view, got = memoryview(buf), 0
        while got < n:
            k = self.inp.recv_into(view[got:])
            if k == 0:
                raise ConnectionError("previous node closed the connection")
            got += k
        return buf

    def recv(self):
        *head, size = HEADER.unpack(self._read(HEADER.size))
        return (*head, self._read(size))


def pack(x):
    return x.cpu().contiguous().view(torch.uint8).numpy().tobytes()


def unpack(buf, tokens, dtype, device):
    return torch.frombuffer(buf, dtype=dtype).view(1, tokens, -1).to(device)


def pack_json(obj):
    return json.dumps(obj).encode()
