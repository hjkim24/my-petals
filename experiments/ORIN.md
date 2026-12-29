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

각 장치에서 `serve.sh`를 `nohup`으로 띄웁니다. 서버가 강제 종료되면 새 PeerID로 다시 시작합니다.

```bash
export MODEL=... PY=.../venv/bin/python DTYPE=fp16
experiments/serve.sh 1 "" DIR       # stage 1. 로그의 /ip4/.../tcp/8000/p2p/... 를 PEER로 사용
experiments/serve.sh 2 $PEER DIR    # stage 2와 예비 서버 (두 장치)
experiments/serve.sh 3 $PEER DIR
```

서버는 등록하기 전에 GPU를 예열합니다(`--warmup`). `COLD=1`로 띄우면 예열하지 않아, 막 켜진 예비 서버의 초기화 시간까지 볼 수 있습니다.

끝낼 때는 `touch DIR/stop` 뒤에 `kill -9 -- -$(cat DIR/server.pid)`를 실행합니다.

## 측정 (클라이언트)

```bash
B="$PY experiments/recovery_bench.py"; C="--model $MODEL --dtype fp16 --peers $PEER"
# 1) 재전송 시간: stage 2 서버 한 대만 켠 상태
$B sweep $C --prompt_lens 128,512 --decoded 32,128,512 --rtt_ms 0,20,50 --bw_mbps 0,10 --repeat 5 --out sweep_orin.json
# 2) 실제 강제 종료: stage 2 서버 두 대를 켠 상태. 두 장치에 SSH로 접속되는 PC에서 kill_watch.sh를 함께 실행
#    PC:  experiments/kill_watch.sh 클라이언트 DIR stage2장치 예비장치
$B e2e $C --prompt_len 128 --prompt_file experiments/prompt.txt --kill_ats 32,128,256 --replay_modes sequential,batch \
   --new_tokens 16 --repeat 5 --kill_cmd "experiments/request_kill.sh DIR {peer}" --out e2e_orin.json
```

RTT와 대역폭은 클라이언트에서 실행되는 `net_proxy.py`로 조절하므로 `tc`나 root 권한이 필요 없습니다.
