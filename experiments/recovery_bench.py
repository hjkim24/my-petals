"""Stage 장애 복구 실험 하네스 (로컬 다중 프로세스, 실제 hivemind P2P 사용).

e2e   : 디코딩 도중 stage2 서버를 SIGKILL 하고, 무장애 실행과 토큰열을 비교
interf: 예비 stage2 서버가 다른 세션을 디코딩하는 중에 복구가 끼어들 때, 그 세션의 스텝 지연을 측정
sweep : 예비 stage2 서버에 과거 입력을 재전송하여 복구 시간을 측정
"""
import argparse, json, os, re, signal, subprocess, sys, time, uuid

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["e2e", "sweep", "interf"])
ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap.add_argument("--model", required=True)
ap.add_argument("--splits", default="5,11,17")
ap.add_argument("--dtype", default="fp32")
ap.add_argument("--replay_mode", default="")
ap.add_argument("--prompt_len", type=int, default=32)
ap.add_argument("--new_tokens", type=int, default=24)
ap.add_argument("--kill_at", type=int, default=12)
ap.add_argument("--decoded", default="32,64,128,256")
ap.add_argument("--rtt_ms", default="0,20,50,100")
ap.add_argument("--bw_mbps", type=float, default=0, help="0=무제한")
ap.add_argument("--chunks", default="")
ap.add_argument("--peers", default="", help="이미 다른 장치에서 실행 중인 서버의 DHT multiaddr (지정하면 서버를 띄우지 않음)")
ap.add_argument("--kill_cmd", default="", help="--peers와 e2e를 함께 쓸 때 장애를 주입할 명령. {peer}는 사용 중인 stage2의 PeerID로 치환")
ap.add_argument("--no_sequential", action="store_true", help="interf에서 순차 재전송 생략")
ap.add_argument("--repeat", type=int, default=3)
ap.add_argument("--threads", default="2")
ap.add_argument("--out", default="")
a = ap.parse_args()
if a.peers and a.mode == "e2e" and not a.kill_cmd: ap.error("--peers와 e2e에는 --kill_cmd가 필요합니다")
if a.out: a.out = os.path.abspath(a.out)
os.environ["OMP_NUM_THREADS"] = a.threads
os.chdir(a.root); sys.path.insert(0, a.root)
import torch
from src.llama_partition import load_stage_model, Stage0
from src.rpc_transport import RpcTransport

LOGD = f"/tmp/rb_{os.getpid()}"; os.makedirs(LOGD)
procs = {}

def spawn(name, stage, i, peers=""):
    log = f"{LOGD}/{name}.log"
    p = subprocess.Popen([sys.executable, "-m", "src.main", "--model", a.model, "--splits", a.splits, "--stage", str(stage),
        "--dtype", a.dtype, "--dht_port", str(18000 + 2 * i), "--rpc_port", str(18001 + 2 * i), "--request_timeout", "600",
        "--dht_initial_peers", peers], stdout=open(log, "w"), stderr=subprocess.STDOUT, start_new_session=True)
    procs[name] = p
    t = time.time()
    while time.time() - t < 180:
        s = open(log).read()
        if "handlers registered" in s:
            return re.search(r"/ip4/[\d.]+/tcp/\d+/p2p/\w+", s).group(0), re.search(r"PeerID: (\w+)", s).group(1)
        if p.poll() is not None: break
        time.sleep(0.3)
    raise RuntimeError(open(log).read()[-3000:])

def kill(name):
    try: os.killpg(procs[name].pid, signal.SIGKILL)
    except ProcessLookupError: pass

dt = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[a.dtype]
sp = [int(x) for x in a.splits.split(",")]
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
res = []
try:
    if a.peers:
        maddr = a.peers
    else:
        maddr, _ = spawn("s1", 1, 0)
        _, id2 = spawn("s2", 2, 1, maddr)
        spawn("s3", 3, 2, maddr)
        if a.mode == "e2e":
            spawn("s2b", 2, 3, maddr)
    s0 = Stage0(load_stage_model(a.model, dev, role="stage0", end=sp[0], dtype=dt), sp[0]).to(dev)
    tx = RpcTransport(device=dev, stage=0, dht_initial_peers=[maddr], timeout=600, temperature=0.0)
    if a.replay_mode: tx.replay_mode = a.replay_mode

    @torch.inference_mode()
    def generate(ids, n, on_step=None):
        sid = str(uuid.uuid4()); L = ids.shape[1]
        h, past = s0(ids, torch.arange(L, device=dev)[None], None, None)
        tx.send_prefill(L, h, sid, L + n); out = [tx.recv_token()]; times = []
        for i in range(n - 1):
            if on_step: on_step(i)
            t = time.perf_counter()
            h, past = s0(torch.tensor([[out[-1]]], device=dev), torch.tensor([[L + i]], device=dev), None, past)
            tx.send_decode_step(L + i + 1, h, sid, L + n, generated_tokens=out)
            out.append(tx.recv_token()); times.append(time.perf_counter() - t)
        return sid, out, times

    g = torch.Generator().manual_seed(1)
    V = s0.config.vocab_size
    if a.mode == "e2e":
        ids = torch.randint(3, V, (1, a.prompt_len), generator=g).to(dev)
        _, ref, _ = generate(ids, a.new_tokens)
        def fail(i):  # 현재 사용 중인 stage2 서버를 강제 종료
            if i == a.kill_at:
                used = tx.remote_info["mini_petals:stage2"]["peer_id"].to_base58()
                if a.peers: subprocess.run(a.kill_cmd.replace("{peer}", used), shell=True, check=True)
                else: kill("s2" if used == id2 else "s2b")
        _, out, times = generate(ids, a.new_tokens, fail)
        first = next((i for i, (x, y) in enumerate(zip(ref, out)) if x != y), None)
        res.append(dict(mode="e2e", replay=a.replay_mode or "original", match=ref == out, first_mismatch=first, kill_at=a.kill_at,
            step_ms=round(1e3 * sorted(times)[len(times) // 2], 1), failed_step_s=round(times[a.kill_at], 3), recovery=getattr(tx, "last_recovery", None)))
    elif a.mode == "interf":
        import asyncio
        from hivemind import MSGPackSerializer, serialize_torch_tensor
        D = s0.config.hidden_size; key = "mini_petals:stage2"
        generate(torch.randint(3, V, (1, 8), generator=g).to(dev), 3)
        async def bg(sid, lat, stop, L):
            async def call(x, prefill, n):
                md = MSGPackSerializer.dumps(dict(session_id=sid, is_prefill=prefill, seq_len=x.shape[1], cur_len=n, temperature=0.0))
                return await tx._call_stage_unary(key, [serialize_torch_tensor(x)], md, 600, True)
            await call(torch.randn(1, L, D, dtype=dt), True, L)
            while not stop.is_set():
                L += 1; t = time.perf_counter()
                await call(torch.randn(1, 1, D, dtype=dt), False, L)
                lat.append((t, time.perf_counter() - t))
        async def trial(N, m, ch):
            sid = str(uuid.uuid4()); lat = []; stop = asyncio.Event()
            if m != "none":
                tx.client_cache.setdefault(key, {})[sid] = [torch.randn(1, a.prompt_len, D, dtype=dt)] + [torch.randn(1, 1, D, dtype=dt) for _ in range(N)]
                tx.replay_mode, tx.replay_chunk = m, ch
            task = asyncio.create_task(bg(str(uuid.uuid4()), lat, stop, 32))
            while len(lat) < 8: await asyncio.sleep(0.01)
            t0 = time.perf_counter()
            if m == "none": await asyncio.sleep(2)
            else: await tx._replay_past_inputs(key, sid, MSGPackSerializer.dumps({"session_id": sid, "temperature": 0.0}))
            t1 = time.perf_counter(); stop.set(); await task
            tx.client_cache.get(key, {}).pop(sid, None)
            d = sorted(l for t, l in lat if t + l >= t0 and t <= t1); base = sorted(l for t, l in lat if t + l < t0)
            return dict(N=N, P=a.prompt_len, mode=m, chunk=ch, recovery_s=round(t1 - t0, 4), max_step_ms=round(1e3 * d[-1], 1),
                        mean_step_ms=round(1e3 * sum(d) / len(d), 1), base_ms=round(1e3 * base[len(base) // 2], 1), steps=len(d))
        for N in map(int, a.decoded.split(",")):
            for m, ch in [("none", 0)] + ([] if a.no_sequential else [("sequential", 0)]) + [("batch", 0)] + [("batch", int(c)) for c in a.chunks.split(",") if c]:
                for r in range(a.repeat):
                    res.append(dict(rep=r, **tx._run_async(trial(N, m, ch))))
                print(res[-1], flush=True)
    else:
        from hivemind import MSGPackSerializer
        D = s0.config.hidden_size; key = "mini_petals:stage2"
        generate(torch.randint(3, V, (1, 8), generator=g).to(dev), 3)  # 연결·워밍업
        modes = [("sequential", 0), ("batch", 0)] + [("batch", int(c)) for c in a.chunks.split(",") if c]
        for N in map(int, a.decoded.split(",")):
            for rtt in map(float, a.rtt_ms.split(",")):
                for m, ch in modes:
                    for r in range(a.repeat):
                        sid = str(uuid.uuid4())
                        hist = [torch.randn(1, a.prompt_len, D, dtype=dt)] + [torch.randn(1, 1, D, dtype=dt) for _ in range(N)]
                        tx.client_cache.setdefault(key, {})[sid] = hist
                        tx.replay_mode, tx.replay_chunk = m, ch
                        tx.emu_rtt, tx.emu_bw = rtt / 1e3, a.bw_mbps * 1e6 / 8
                        md = MSGPackSerializer.dumps({"session_id": sid, "temperature": 0.0})
                        t = time.perf_counter(); tx._run_async(tx._replay_past_inputs(key, sid, md)); el = time.perf_counter() - t
                        del tx.client_cache[key][sid]
                        res.append(dict(N=N, P=a.prompt_len, rtt_ms=rtt, bw=a.bw_mbps, mode=m, chunk=ch, rep=r, s=round(el, 4)))
                    print(res[-1], flush=True)
finally:
    for n in procs: kill(n)
print("RESULT", json.dumps(res[-1]))
if a.out: json.dump(res, open(a.out, "w"), indent=1)
import multiprocessing
for c in multiprocessing.active_children(): c.kill()  # 클라이언트 DHT 프로세스 정리
if tx.p2p is not None: tx.p2p._terminate()
os._exit(0)
