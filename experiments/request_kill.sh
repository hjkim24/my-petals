#!/bin/bash
# 클라이언트에서 실행. 종료할 PeerID를 DIR/kill.req에 쓰고, 다른 장치에 접속할 수 있는 쪽(kill_watch.sh)이 처리할 때까지 기다린다.
# 사용: request_kill.sh DIR PEER_ID
rm -f "$1/kill.done"; echo "$2" > "$1/kill.tmp"; mv "$1/kill.tmp" "$1/kill.req"
for _ in $(seq 600); do [ -e "$1/kill.done" ] && exit 0; sleep 0.1; done
echo "kill 요청 시간 초과" >&2; exit 1
