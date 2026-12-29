# Orin Nano에서 재측정하기

장치 5대를 씁니다: 클라이언트(stage 0), stage 1, stage 2, stage 2 예비, stage 3. 모두 같은 유선 LAN에 둡니다.
아래 절차는 아직 Orin Nano에서 실행해 보지 않았습니다.

## 준비 (모든 장치)

1. JetPack에 맞는 CUDA용 PyTorch를 설치하고 `python -c "import torch; print(torch.cuda.is_available())"`가 `True`인지 확인합니다.
2. `pip install "transformers==4.43.4" "hivemind==1.1.11" "multiaddr>=0.1.1" "numpy<2" accelerate` (PyTorch가 바뀌지 않았는지 다시 확인)
3. `file $(python -c "import hivemind,os;print(os.path.dirname(hivemind.__file__))")/hivemind_cli/p2pd`가 ARM aarch64 ELF가 아니면,
   go-libp2p-daemon 릴리스 v0.5.0.hivemind1의 `p2pd-linux-arm64`로 바꿉니다.
   sha256: `046f18480c785a84bdf139d7486086d379397ca106cb2f0191598da32f81447a`
4. 전력 모드를 통일하고 기록합니다: `sudo nvpmodel -q`, `sudo jetson_clocks`
5. 모델 TinyLlama-1.1B-Chat-v1.0을 같은 경로에 받습니다. 각 서버는 전체 가중치를 CPU로 읽은 뒤 자기 층만 남기므로, 큰 모델은 메모리가 부족할 수 있습니다.

## 서버 실행

```bash
# stage 1 (먼저 실행하고, 로그의 DHT multiaddr를 PEER로 사용)
python -m src.main --model $MODEL --splits 5,11,17 --dtype fp16 --stage 1 --dht_port 8000 --rpc_port 8001 --request_timeout 600
# stage 2, stage 2 예비, stage 3 (각 장치에서 --stage만 바꿔 실행)
python -m src.main --model $MODEL --splits 5,11,17 --dtype fp16 --stage 2 --dht_port 8000 --rpc_port 8001 --request_timeout 600 --dht_initial_peers $PEER
```

## 측정 (클라이언트)

```bash
B="python experiments/recovery_bench.py"; C="--model $MODEL --dtype fp16 --peers $PEER"
$B sweep  $C --prompt_len 128 --decoded 32,64,128,256 --rtt_ms 0,50 --repeat 5 --out sweep_orin.json
$B interf $C --prompt_len 128 --decoded 384 --chunks 32,64,128,256 --no_sequential --repeat 10 --out interf_orin.json
# 장애 주입: 사용 중인 stage 2의 PeerID가 {peer}로 들어가므로, 그 장치의 서버를 kill -9 하는 스크립트를 지정
$B e2e    $C --replay_mode batch --kill_cmd "./kill_by_peer.sh {peer}"
```

`sweep`과 `interf`는 stage 2 서버 한 대만 켜 둔 상태에서 실행해야 항상 같은 장치를 측정합니다.
