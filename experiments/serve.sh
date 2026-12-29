#!/bin/bash
# stage 서버를 실행하고, 강제 종료되면 다시 띄운다. 사용: serve.sh STAGE PEER("" 이면 첫 서버) DIR [DHT_PORT RPC_PORT]
# 필요한 환경 변수: MODEL, PY(venv의 python), 선택: DTYPE, COLD=1(예열하지 않음)
# 로그 DIR/server.log, 서버 프로세스 그룹 DIR/server.pid. 끝낼 때는 DIR/stop 파일을 만든 뒤 서버 그룹을 종료한다.
cd "$(dirname "$0")/.."; mkdir -p "$3"; rm -f "$3/stop"
while [ ! -e "$3/stop" ]; do
  setsid "$PY" -m src.main --model "$MODEL" --splits 5,11,17 --dtype "${DTYPE:-fp16}" --stage "$1" \
    --dht_port "${4:-8000}" --rpc_port "${5:-8001}" --request_timeout 600 --dht_initial_peers "$2" $([ "$COLD" = 1 ] || echo --warmup) >> "$3/server.log" 2>&1 &
  echo $! > "$3/server.pid"; wait $!; sleep 2
done
