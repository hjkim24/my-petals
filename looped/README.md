# 루프 트랜스포머 분산 추론 실행기

Ouro-2.6B(48개 층을 4번 반복)를 Orin Nano 6대에 나눠 돌리면서, 가중치를 몇 배로 복제할지(`--replication`)에 따른 속도와 메모리를 잽니다. 노드는 고리 모양으로 이어져 다음 노드에 직접 보내고, 중앙 클라이언트를 거치지 않습니다.

| 배치 | 노드당 층 | 토큰당 전송 | 가중치+KV, 2048토큰 | 4096토큰 | 8192토큰 |
|---|---|---|---|---|---|
| 6대, `--replication 1` (루프 배치) | 8 | 24 | 1.27 GiB | 1.77 GiB | 2.77 GiB |
| 6대, `--replication 2` | 16 | 12 | 2.03 GiB | 2.53 GiB | 3.53 GiB |
| 6대, `--replication 4` (펼친 배치) | 32 | 6 | 3.56 GiB | 4.06 GiB | 5.06 GiB |
| 1대 | 48 | 0 | 7.97 GiB | 10.97 GiB | 16.97 GiB |

BF16 계산값입니다. 여러 노드일 때 0번 노드는 임베딩과 출력층 0.38 GiB가 더 필요하고, 1대 행에는 이미 포함했습니다. PyTorch와 CUDA가 쓰는 메모리는 들어 있지 않습니다. 모델 설정의 최대 길이는 65536토큰입니다.

## 보드에서 실행

필요한 것: PyTorch, numpy, safetensors, 그리고 [Ouro-2.6B](https://huggingface.co/ByteDance/Ouro-2.6B)의 `config.json`과 `model.safetensors`(5.3GB). transformers는 필요 없습니다.

여섯 보드에서 `--node`만 0~5로 바꿔 같은 명령을 실행합니다. 순서는 상관없습니다.

```bash
python looped/run_node.py --node 0 --hosts IP0:7000,IP1:7000,IP2:7000,IP3:7000,IP4:7000,IP5:7000 \
  --model-dir ~/ouro-2.6b --replication 1 --max-ctx 4096 \
  --prompt-ids looped/prompt_gpl3.json --prompt-len 4000 --prefill-each --gen 64 --rtt-ms 0,2,10,50 --repeats 3 --out results.jsonl
```

- 방화벽 때문에 들어오는 연결을 받지 못하는 보드(on-6)가 있으면 모든 노드에 `--no-inbound 번호`를 똑같이 붙입니다. 그 노드가 양쪽 연결을 먼저 열고, 데이터 흐름은 그대로입니다. 방화벽 설정은 바꿀 필요가 없습니다.
- 측정 관련 옵션(`--prompt-len` 이하)은 0번 노드의 값만 쓰입니다.
- `--prefill-each`가 없으면 프롬프트를 지연 없이 한 번만 처리하고, 그 KV 캐시에서 지연별 생성을 반복합니다(첫 토큰 시간은 지연 0의 값).
- `prompt_gpl3.json`은 GPL-3 라이선스 본문을 Ouro 토크나이저로 나눈 7639토큰입니다.
- 결과 요약, 예측값, 배치 간 토큰 일치 확인: `python looped/summarize.py results*.jsonl`
- 가중치 없이 먼저 시험하려면 `--random-weights`를 붙입니다(`config.json`만 필요).
- 포트에는 인증이 없으니 실험실 내부망에서만 쓰세요.

## 실험 계획

지표: 토큰당 시간, 첫 토큰까지의 시간, 노드당 최대 메모리, 들어가는 최대 문맥 길이, 토큰당 전송 횟수와 전송량, 6대 합계 토큰당 에너지(보드 전체 전력을 적분).
모든 배치가 같은 가중치로 4번 반복하므로 정확도는 따로 재지 않고, 실제 가중치에서 세 배치의 출력 토큰이 같은지 확인합니다.

1. **지연과 속도**: 문맥 4096토큰(프롬프트 4000)에서 복제 1, 2, 4배마다 왕복 지연 0, 2, 10, 50ms의 토큰당 시간과 첫 토큰까지의 시간을 3번씩 잽니다(`--prefill-each`). 그림 1.
2. **메모리와 문맥 길이**: 복제 배수마다 `--max-ctx` 2048, 4096, 8192로 띄워 노드별 최대 메모리를 기록하고, 어디까지 들어가는지 봅니다. 표 1.
3. **예측식 확인**: 토큰당 시간 = 계산 시간 + 전송 횟수 x 편도 지연. 지연 0에서 잰 값으로 나머지를 예측해 비교합니다.
4. **대조**: 가능하면 한 지점을 `tc netem`으로 다시 잽니다.

1대 기준값은 2048토큰에서도 보드 메모리(7.4 GiB)를 넘어 잴 수 없습니다.

보드별로 쓸 수 있는 메모리는 4.8~6.0 GiB입니다(2026-12-29 점검, on-4가 4.8, on-3이 5.2로 가장 적음). PyTorch와 CUDA 몫을 0.5~1 GiB로 어림하면:

- 1배와 2배는 8192토큰까지 들어갈 것으로 봅니다(2배는 on-4에서 여유가 적음).
- 4배는 4096토큰이 아슬아슬하고, 8192토큰(5.06 GiB)은 on-4에 들어가지 않습니다.
- 4배가 4096토큰에서 실패하면 그림 1의 세 배치를 모두 3072토큰(4배 기준 3.81 GiB)으로 낮춥니다.
- 임베딩을 더 갖는 0번 노드는 여유가 가장 많은 보드에 둡니다. `--hosts` 순서로 정합니다.

## 네트워크 지연

`--rtt-ms`와 `--mbps`는 보내기 전에 기다려서 지연과 대역폭을 흉내 냅니다(편도 = 왕복/2). 요청 하나만 처리해 전송 중인 메시지가 늘 하나이므로 링크 지연과 같은 효과이고, `tc netem`과 달리 보드의 다른 통신에 영향을 주지 않습니다. 논문에는 이 방식을 밝히고, 가능하면 `tc netem`으로 한 지점을 대조하세요.

## 한 컴퓨터에서 시험

```bash
python looped/run_local.py --nodes 6 --replication 1 --model-dir DIR --random-weights --max-ctx 1024 --device cpu
python looped/check_reference.py DIR   # 공개된 Ouro 코드와 출력 비교 (transformers 4.55 필요)
```

항상 4번 반복하며 조기 종료는 쓰지 않습니다. 아직 Jetson과 실제 가중치로는 실행하지 않았습니다.

## 보드 한 대에서 점검

2.6B 전체는 한 대에 들어가지 않아서, 두 가지를 나눠 확인합니다.

```bash
python looped/board_check.py weights --model-dir DIR --out check.jsonl   # tokenizer.json과 tokenizers 패키지 필요
python looped/board_check.py memory --model-dir DIR --replication 4 --max-ctx 4096 --out check.jsonl
```

- `weights`: 층을 하나씩 디스크에서 읽어 영어 문단을 통과시키고 손실값을 출력합니다. 가중치를 제대로 읽으면 무작위 추측(10.8)보다 훨씬 낮아야 합니다.
- `memory`: 6대 중 한 노드의 몫만 올려 KV 캐시를 끝까지 채우고, 최대 메모리와 토큰당 계산 시간을 잽니다.
- 보드의 남은 메모리가 300 MiB 아래로 떨어지면 스스로 멈춥니다(종료 코드 3).

## 디스크가 부족한 보드

`split_weights.py`로 한 노드에 필요한 층만 담은 작은 가중치 파일을 만들 수 있습니다. 세 배치에 모두 쓸 때 0번은 3.7GB, 2, 3, 5번은 3.3GB입니다. 1번과 4번은 결국 모든 층이 필요해서 4.9GB이니, 디스크가 부족한 보드에는 2, 3, 5번 중 하나를 맡기세요(전체 파일은 5.3GB). 전체 파일이 있는 보드에서 만들어 복사하면 됩니다.

```bash
python looped/split_weights.py ~/ouro-2.6b ~/ouro-2.6b-node3 --node 3
```
