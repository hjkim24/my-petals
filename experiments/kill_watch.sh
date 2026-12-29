#!/bin/bash
# 모든 장치에 SSH로 접속할 수 있는 PC에서 실행. 사용: kill_watch.sh CLIENT DIR HOST...
# CLIENT의 DIR/kill.req를 보고, 그 PeerID로 실행 중인 HOST의 서버(DIR/server.pid 그룹)만 kill -9 한다.
# 시험용으로 RUN=local 이면 SSH 없이 HOST를 디렉터리로 해석한다.
C=$1; D=$2; shift 2
on() { if [ "$RUN" = local ]; then bash -c "$2"; else ssh -n -o BatchMode=yes "$1" "$2"; fi; }
while sleep 0.3; do
  P=$(on "$C" "cat $D/kill.req 2>/dev/null") || continue
  [ -n "$P" ] || continue
  for H in "$@"; do
    S=$D; [ "$RUN" = local ] && S=$H
    on "$H" "grep -a 'PeerID:' $S/server.log | tail -1 | grep -q '$P' && kill -9 -- -\$(cat $S/server.pid)" && \
      on "$C" "rm -f $D/kill.req; touch $D/kill.done" && echo "$(date +%T) killed $H $P" && break
  done
done
