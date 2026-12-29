"""Start every node on this machine and pass the other arguments through to run_node.py.

python looped/run_local.py --nodes 4 --replication 1 --model-dir DIR --max-ctx 512 ...
"""
import os
import socket
import subprocess
import sys
import time

args = sys.argv[1:]
i = args.index("--nodes")
n = int(args[i + 1])
del args[i:i + 2]
socks = [socket.socket() for _ in range(n)]
for s in socks:
    s.bind(("127.0.0.1", 0))
hosts = ",".join(f"127.0.0.1:{s.getsockname()[1]}" for s in socks)
for s in socks:
    s.close()
script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_node.py")
procs = [subprocess.Popen([sys.executable, script, "--node", str(k), "--hosts", hosts, *args]) for k in range(n)]
try:
    while any(p.poll() is None for p in procs) and not any(p.poll() for p in procs):
        time.sleep(0.1)
finally:  # one failed node would leave the others waiting
    for p in procs:
        if p.poll() is None:
            p.terminate()
sys.exit(max(abs(p.wait()) for p in procs))
