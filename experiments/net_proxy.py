"""지연과 대역폭을 제한하는 TCP 중계기 (root 권한 불필요).

한 방향마다 rtt/2 만큼 늦추고 bw 로 전송 속도를 제한한다. TCP 연결은 중계기에서 끊어지므로 WAN의 TCP 혼잡 제어까지 재현하지는 않는다.
사용: python net_proxy.py RTT_MS BW_MBPS(0=무제한) LISTEN_PORT=HOST:PORT ...
"""
import asyncio, socket, sys, time

async def pipe(reader, writer, delay, bps):
    q = asyncio.Queue(maxsize=4096)
    async def pump():
        free = time.monotonic()  # 링크가 비는 시각
        while data := await reader.read(16384):
            free = max(free, time.monotonic()) + (len(data) / bps if bps else 0)
            await q.put((free + delay, data))
            if bps and free - time.monotonic() > 0.05: await asyncio.sleep(free - time.monotonic() - 0.05)
        await q.put((0, b""))
    task = asyncio.create_task(pump())
    try:
        while True:
            at, data = await q.get()
            if not data: break
            if (w := at - time.monotonic()) > 0: await asyncio.sleep(w)
            writer.write(data); await writer.drain()
    except (ConnectionError, asyncio.CancelledError): pass
    finally:
        task.cancel(); writer.close()

async def main():
    delay, bps = float(sys.argv[1]) / 2e3, float(sys.argv[2]) * 1e6 / 8
    def handler(host, port):
        async def h(r, w):
            r2, w2 = await asyncio.open_connection(host, port)
            for x in (w, w2): x.get_extra_info("socket").setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            await asyncio.gather(pipe(r, w2, delay, bps), pipe(r2, w, delay, bps), return_exceptions=True)
        return h
    for spec in sys.argv[3:]:
        lp, dst = spec.split("="); host, port = dst.rsplit(":", 1)
        await asyncio.start_server(handler(host, int(port)), "127.0.0.1", int(lp))
    print("ready", flush=True)
    await asyncio.Event().wait()

asyncio.run(main())
