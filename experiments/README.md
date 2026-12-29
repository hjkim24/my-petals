# 장애 복구 실험

`recovery_bench.py`는 stage 서버를 로컬 프로세스로 띄우고 실제 hivemind P2P 경로로 측정합니다.

- `e2e`: 디코딩 중 stage2 서버를 SIGKILL 하고 무장애 실행과 토큰열 비교
- `sweep`: 순차 재전송, 일괄 재전송, 전체 재계산(restart)의 시간 (`--prompt_lens`, `--decoded`, `--rtt_ms`, `--bw_mbps`). RTT와 대역폭은 `net_proxy.py`가 조절
- `interf`: 예비 서버가 다른 세션을 디코딩하는 중에 복구가 들어올 때 그 세션의 최대 스텝 지연 (`--chunks`)

`results/prelim_cpu_*.json`은 예비 결과입니다. 4코어 CPU, 임의 초기화한 1.1B급 Llama(2048차원, 22층, splits 5,11,17), fp32,
프롬프트 128토큰. RTT는 이전 버전에서 재전송 RPC마다 대기 시간을 넣어 흉내 낸 값이고 대역폭 제한은 없습니다. 논문 수치로 쓰려면 GPU와 실제 가중치로 다시 측정해야 합니다.

hivemind 1.1.11 wheel에는 macOS용 p2pd가 들어 있어, Linux에서는 공식 릴리스(go-libp2p-daemon v0.5.0.hivemind1)의 p2pd-linux-amd64로 바꿔야 합니다.
