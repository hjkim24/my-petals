"""Stage 장애 복구 실험 하네스 (로컬 다중 프로세스, 실제 hivemind P2P 사용).

e2e   : 디코딩 도중 stage2 서버를 SIGKILL 하고, 무장애 실행과 토큰열을 비교
interf: 예비 stage2 서버가 다른 세션을 디코딩하는 중에 복구가 끼어들 때, 그 세션의 스텝 지연을 측정
sweep : 예비 stage2 서버에 과거 입력을 재전송하여 복구 시간을 측정 (restart = 토큰만 갖고 모든 stage를 처음부터 다시 계산)
        RTT와 대역폭은 net_proxy.py를 거치게 하여 조절한다.
"""
import argparse, json, os, re, signal, subprocess, sys, tempfile, time, uuid

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["e2e", "sweep", "interf"])
ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap.add_argument("--model", required=True)
ap.add_argument("--splits", default="5,11,17")
ap.add_argument("--dtype", default="fp32")
ap.add_argument("--replay_mode", default="")
ap.add_argument("--prompt_len", type=int, default=32)
ap.add_argument("--prompt_file", default="", help="e2e에서 임의 토큰 대신 쓸 텍스트 파일 (앞에서 prompt_len 토큰 사용)")
ap.add_argument("--kill_ats", default="", help="e2e에서 여러 장애 시점을 차례로 측정 (--peers 전용, 매번 서버 복구 대기)")
ap.add_argument("--replay_modes", default="", help="e2e에서 여러 방식을 차례로 측정, 예: sequential,batch")
ap.add_argument("--new_tokens", type=int, default=24)
ap.add_argument("--kill_at", type=int, default=12)
ap.add_argument("--prompt_lens", default="", help="sweep에서 여러 프롬프트 길이, 예: 128,512")
ap.add_argument("--decoded", default="32,64,128,256")
ap.add_argument("--rtt_ms", default="0,20,50,100")
ap.add_argument("--bw_mbps", default="0", help="쉼표로 구분, 0=무제한. --rtt_ms와 모든 조합을 측정")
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

LOGD = tempfile.mkdtemp(prefix="rb_")  # 위치는 TMPDIR로 바꿀 수 있음
if torch.cuda.is_available(): torch.cuda.set_per_process_memory_fraction(0.5)  # Jetson은 CPU와 메모리를 공유하므로 상한을 둔다

def check_memory(min_mb=1000):
    """가용 메모리가 부족하면 보드가 멈추기 전에 측정을 중단한다."""
    mb = int(re.search(r"MemAvailable:\s+(\d+)", open("/proc/meminfo").read()).group(1)) // 1024
    if mb < min_mb: raise RuntimeError(f"가용 메모리 {mb} MiB < {min_mb} MiB, 측정 중단")
    return mb
procs = {}

def spawn(name, stage, i, peers=""):
    log = f"{LOGD}/{name}.log"
    p = subprocess.Popen([sys.executable, "-m", "src.main", "--model", a.model, "--splits", a.splits, "--stage", str(stage),
        "--dtype", a.dtype, "--dht_port", str(18000 + 2 * i), "--rpc_port", str(18001 + 2 * i), "--request_timeout", "600",
        "--dht_initial_peers", peers, "--warmup"], stdout=open(log, "w"), stderr=subprocess.STDOUT, start_new_session=True)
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
        if a.prompt_file:
            from transformers import AutoTokenizer
            ids = AutoTokenizer.from_pretrained(a.model)(open(a.prompt_file).read(), return_tensors="pt").input_ids[:, :a.prompt_len].to(dev)
            assert ids.shape[1] == a.prompt_len, "프롬프트 파일이 짧습니다"
        else:
            ids = torch.randint(3, V, (1, a.prompt_len), generator=g).to(dev)
        key = "mini_petals:stage2"
        def alive():  # DHT에 등록된 stage2 서버 (죽은 서버도 TTL 동안 남는다)
            v = tx.dht.get(key, latest=True)
            return {str(k) for k in v.value} if v else set()
        dead = set()
        for r in range(a.repeat):
            for at in ([int(x) for x in a.kill_ats.split(",")] if a.kill_ats else [a.kill_at]):
                for m in (a.replay_modes.split(",") if a.replay_modes else [a.replay_mode]):
                    if m: tx.replay_mode = m
                    t = time.time()
                    while len(alive() - dead) < 2:  # 예비 서버가 준비될 때까지 대기
                        if time.time() - t > 300: raise RuntimeError("stage2 서버가 2대가 되지 않음")
                        time.sleep(1)
                    check_memory(); n = at + a.new_tokens; tx.last_recovery = None
                    _, ref, _ = generate(ids, n)
                    def fail(i):  # 현재 사용 중인 stage2 서버를 강제 종료
                        if i == at:
                            used = tx.remote_info[key]["peer_id"].to_base58(); dead.add(used)
                            if a.peers: subprocess.run(a.kill_cmd.replace("{peer}", used), shell=True, check=True)
                            else: kill("s2" if used == id2 else "s2b")
                    _, out, times = generate(ids, n, fail)
                    tx.client_cache.clear()
                    first = next((i for i, (x, y) in enumerate(zip(ref, out)) if x != y), None)
                    res.append(dict(mode="e2e", replay=m or "original", rep=r, P=a.prompt_len, match=ref == out, first_mismatch=first, kill_at=at,
                        step_ms=round(1e3 * sorted(times)[len(times) // 2], 1), failed_step_s=round(times[at], 3), recovery=getattr(tx, "last_recovery", None),
                        ref=ref, out=out))
                    print({k: v for k, v in res[-1].items() if k not in ("ref", "out")}, flush=True)
                    if a.out: json.dump(res, open(a.out, "w"), indent=1)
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
        from multiaddr import Multiaddr
        import asyncio
        from hivemind.p2p import P2P
        P2P.DHT_MODE_MAPPING["off"] = {}  # hivemind의 "client"는 DHT를 끄지 않으므로 옵션 없이 띄우는 항목을 더한다
        D = s0.config.hidden_size; key = "mini_petals:stage2"
        generate(torch.randint(3, V, (1, 8), generator=g).to(dev), 3)  # 서버 발견
        addr = {}
        for k in tx.stage_keys:
            m = next(x for x in tx.remote_info[k]["maddrs"] if x.startswith("/ip4/") and "/tcp/" in x)
            addr[k] = m.split("/")[2] + ":" + m.split("/")[4]
        modes = [x for x in a.replay_modes.split(",") if x] or ["sequential", "batch", "restart"]
        for j, (rtt, bw) in enumerate((x, y) for x in map(float, a.rtt_ms.split(",")) for y in map(float, a.bw_mbps.split(","))):
            # 네트워크 조건마다 새 클라이언트 P2P와 중계기를 만들어 모든 RPC가 중계기를 지나게 한다
            base = 19000 + 10 * j
            px = subprocess.Popen([sys.executable, os.path.join(a.root, "experiments/net_proxy.py"), str(rtt), str(bw)] +
                                  [f"{base + i}={addr[k]}" for i, k in enumerate(tx.stage_keys)], stdout=subprocess.PIPE, text=True, start_new_session=True)
            procs["proxy"] = px; assert px.stdout.readline().strip() == "ready"
            want = {tx.remote_info[k]["peer_id"].to_base58(): f"/ip4/127.0.0.1/tcp/{base + i}" for i, k in enumerate(tx.stage_keys)}
            async def via_proxy():
                """세 stage와의 연결이 모두 중계기를 지나는지 확인한다."""
                got = {}
                for x in await tx.p2p.list_peers():
                    got.setdefault(x.peer_id.to_base58(), set()).update(map(str, x.addrs))
                return all(got.get(pid) == {ad} for pid, ad in want.items()), got
            async def swap():
                # libp2p DHT가 서버의 실제 주소를 알려 주면 중계기를 건너뛰고 직접 연결될 수 있어, DHT와 수신 대기를 끈 클라이언트를 쓴다
                for _ in range(10):
                    old, tx.p2p = tx.p2p, await P2P.create(dht_mode="off", no_listen=True, auto_nat=False, nat_port_map=False, use_relay=False)
                    await old.shutdown()
                    for i, k in enumerate(tx.stage_keys):
                        await tx.p2p._client.connect(tx.remote_info[k]["peer_id"], [Multiaddr(want[tx.remote_info[k]["peer_id"].to_base58()])])
                    await asyncio.sleep(3)
                    ok, got = await via_proxy()
                    if ok: return
                    print("RECONNECT", got, flush=True)
                raise RuntimeError("중계기를 거치는 연결을 만들지 못함")
            tx._run_async(swap())
            generate(torch.randint(3, V, (1, 8), generator=g).to(dev), 6)
            for P in map(int, str(a.prompt_lens or a.prompt_len).split(",")):
                for N in map(int, a.decoded.split(",")):
                    for m in modes:
                      for attempt in range(5):
                        n0 = len(res)
                        for r in range(-1, a.repeat):  # r=-1은 워밍업이며 기록하지 않음
                            if r < 0 and m == "sequential": continue
                            sid = str(uuid.uuid4()); mem = check_memory(); c0 = tx.compute_s
                            if m == "restart":
                                ids = torch.randint(3, V, (1, P + N), generator=g).to(dev)
                                t = time.perf_counter()
                                with torch.inference_mode():
                                    h, _ = s0(ids, torch.arange(P + N, device=dev)[None], None, None)
                                tx.send_prefill(P + N, h, sid, P + N + 1); tx.recv_token(); el = time.perf_counter() - t
                            else:
                                tx.client_cache.setdefault(key, {})[sid] = [torch.randn(1, P, D, dtype=dt)] + [torch.randn(1, 1, D, dtype=dt) for _ in range(N)]
                                tx.replay_mode = m
                                md = MSGPackSerializer.dumps({"session_id": sid, "temperature": 0.0})
                                t = time.perf_counter(); tx._run_async(tx._replay_past_inputs(key, sid, md)); el = time.perf_counter() - t
                            comp = tx.compute_s - c0
                            tx.client_cache.clear()
                            if r >= 0: res.append(dict(N=N, P=P, rtt_ms=rtt, bw=bw, mode=m, rep=r, s=round(el, 4), compute_s=round(comp, 4), mem_mb=mem))
                        ok, got = tx._run_async(via_proxy())
                        if ok: break
                        del res[n0:]; print("BYPASS, 이 조건을 다시 측정", got, flush=True); tx._run_async(swap())
                      else: raise RuntimeError("중계기 우회가 반복됨")
                      print(res[-1], flush=True)
                      if a.out: json.dump(res, open(a.out, "w"), indent=1)
            kill("proxy")
finally:
    for n in procs: kill(n)
print("RESULT", json.dumps(res[-1]))
if a.out: json.dump(res, open(a.out, "w"), indent=1)
import multiprocessing
for c in multiprocessing.active_children(): c.kill()  # 클라이언트 DHT 프로세스 정리
if tx.p2p is not None: tx.p2p._terminate()
os._exit(0)
