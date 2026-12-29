"""Length-prefixed messages over a TCP ring: every node sends only to the next node."""
import json
import socket
import struct
import time

import torch

HEADER = struct.Struct("<BIIIdddQ")  # kind, visit, pos, tokens, delay_s, bytes_per_s, compute_s, payload bytes
DATA, REPORT, STOP, HELLO = range(4)


MAGIC = b"looped-ring"
LINK = struct.Struct(f"<{len(MAGIC)}sII")  # magic, sending node, receiving node


class Ring:
    """Node k sends to node k+1. Normally k opens that connection; if a firewall keeps k+1 from accepting
    any, k+1 opens it instead, and data still flows from k to k+1."""

    def __init__(self, node, hosts, no_inbound=(), timeout=300):
        n = len(hosts)
        nxt, prev = (node + 1) % n, (node - 1) % n
        if nxt in no_inbound and node in no_inbound or prev in no_inbound and node in no_inbound:
            raise ValueError("two neighbouring nodes cannot both refuse incoming connections")
        deadline = time.time() + timeout
        wanted, dial, links = set(), [], {}
        for link, peer in (((node, nxt), nxt), ((prev, node), prev)):
            opener = link[1] if link[1] in no_inbound else link[0]
            if opener == node:
                dial.append((link, peer))
            else:
                wanted.add(link)
        server = None
        if wanted:
            server = socket.socket()
            server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server.bind(("0.0.0.0", int(hosts[node][1])))
            server.listen(4)
        for link, peer in dial:
            while True:
                try:
                    sock = socket.create_connection((hosts[peer][0], int(hosts[peer][1])), timeout=5)
                    break
                except OSError:
                    if time.time() > deadline:
                        raise
                    time.sleep(0.5)
            sock.sendall(LINK.pack(MAGIC, *link))
            links[link] = sock
        while wanted:
            server.settimeout(max(0.1, deadline - time.time()))
            sock, _ = server.accept()
            sock.settimeout(5)
            try:
                magic, *link = LINK.unpack(self._read(sock, LINK.size))
            except (OSError, struct.error):
                magic, link = b"", ()
            if magic != MAGIC or tuple(link) not in wanted:
                sock.close()
                continue
            wanted.remove(tuple(link))
            links[tuple(link)] = sock
        if server:
            server.close()
        self.out, self.inp = links[node, nxt], links[prev, node]
        for s in (self.inp, self.out):
            s.settimeout(None)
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

    @staticmethod
    def _read(sock, n):
        buf = bytearray(n)
        view, got = memoryview(buf), 0
        while got < n:
            k = sock.recv_into(view[got:])
            if k == 0:
                raise ConnectionError("previous node closed the connection")
            got += k
        return buf

    def recv(self):
        *head, size = HEADER.unpack(self._read(self.inp, HEADER.size))
        return (*head, self._read(self.inp, size))


def pack(x):
    return x.cpu().contiguous().view(torch.uint8).numpy().tobytes()


def unpack(buf, tokens, dtype, device):
    return torch.frombuffer(buf, dtype=dtype).view(1, tokens, -1).to(device)


def pack_json(obj):
    return json.dumps(obj).encode()
