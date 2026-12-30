# DreamBench++ SDXL 추가 비교

저장소 루트에서 아래 두 명령은 로컬 검증만 한다. Modal 작업을 제출하지 않는다.

```sh
.venv-flux/bin/python sdxl_comparison/modal_app.py
.venv-flux/bin/python -m unittest discover -s sdxl_comparison/tests
```

## 진행 상태

`.venv-flux/bin/python sdxl_comparison/status.py`로 [runs.json](runs.json)에 저장된 두 작업의 진행률과 평가 파일 유무를 조회한다. 생성 이미지를 내려받지 않는다. 전체 진행률에는 검증을 마친 파일럿도 포함된다.

## 두 계정 분할 실행

Style 540장은 louislee(프로필 method-comparison-dbpp, $9), Conceptrol 1,170장은 woojin716($22 중 이전 작업 여유분 $0.25를 제외한 $21.75)에 배정한다. 두 계정에서 같은 이름의 볼륨을 독립적으로 사용한다. Style은 방법별 1개씩 최대 L4 3개, Conceptrol은 L4 3개를 사용한다. 각각 파일럿 9장과 3장을 포함한다. 예비비는 계정별 $1.25이며 10% 시간 여유를 적용한다. 아래는 제출 명령이며 진행 중에는 재실행하지 않는다.

```sh
MODAL_PROFILE=method-comparison-dbpp .venv-flux/bin/modal run -d sdxl_comparison/modal_app.py --scope style --mode full
MODAL_PROFILE=woojin716 .venv-flux/bin/modal run -d sdxl_comparison/modal_app.py --scope conceptrol --mode full
```

해당 계정의 평가만 재실행할 때는 같은 프로필과 scope로 --mode metrics를 사용한다. CSD는 Style 계정에서만 계산한다. 생성 시간과 GPU 메모리는 각 방법의 lane-pilot.json에 기록된다.

## 파일럿 기록

2026-12-30에 방법당 3장씩 생성했다. Style은 ip-style 24.15초, InstantStyle 23.29초, MaskST 23.46초로 전체 $5.11을 예상했다. [Subject 최초 작업](https://modal.com/apps/woojin716/main/ap-21bfTWLozm41VVz3X38sl3)은 ip-plus 47.97초, Conceptrol 47.43초로 합계 $34.29를 예상해 파일럿에서 종료했다. 사용자 요청으로 ip-plus는 본 생성과 평가에서 제외했다. Conceptrol만 재개하여 기존 3장을 검증 후 재사용한다. 기존 파일럿 비용 포함 약 $17.73으로 추정한다. 이 금액은 실제 청구액과 다를 수 있다.

## 참고용 단일 계정 비용과 실행 (5개 방법)

[Modal 공개 단가](https://modal.com/pricing)로 L4 1개, CPU 2코어, 메모리 16GiB를 초당 $0.00026772로 가정했다. 파일럿 5회와 본 실행 9개 작업에 각각 로딩 90초를 가정하고, 본 실행 예상 시간에 10%를 더했다. 준비·평가 등으로 $2를 따로 잡았다. 아래는 실측 전 시나리오다.

| 전체 가중 평균 초/장 | 총 추정액 |
|---:|---:|
| 15 | $15.08 |
| 20 | $19.31 |
| 23 | $21.86 |
| 25 | $23.55 |
| 30 | $27.79 |

Style 540장과 Subject 2,340장으로 가중한다. L4 최대 3개를 동시에 사용한다. Style은 방법별 1개, Subject는 방법당 3개로 나눠 순차 실행한다. 병렬화는 대기 시간을 줄이고 로딩 비용을 늘린다. GPU 메모리 적합성, 처리량, 실제 잔액은 미확인이다.

아래 명령은 **유료**이며 필요한 모드 하나만 실행한다. 저장소 루트 기준이다.

```sh
export MODAL_PROFILE=woojin716
# 방법별 3장씩 총 15장만 생성
.venv-flux/bin/modal run -d sdxl_comparison/modal_app.py --mode pilot
# 파일럿 포함, 예상 $22 이내일 때 전체 생성 및 평가
.venv-flux/bin/modal run -d sdxl_comparison/modal_app.py --mode full
# 추가 $3까지 허용하는 경우의 예시
.venv-flux/bin/modal run -d sdxl_comparison/modal_app.py --mode full --budget 25
# 생성 완료 후 평가만 재시도
.venv-flux/bin/modal run -d sdxl_comparison/modal_app.py --mode metrics
```

full은 파일럿의 생성 시간과 작업당 최소 90초의 로딩 시간을 반영한다. 추정액이 설정값을 넘으면 파일럿에서 종료한다. 통과하면 작업별 시간 예산을 배분하고 다음 이미지 시작 전에 검사한다. 설정값은 계정 결제 상한이 아니다. 진행 중인 이미지, 실제 CPU·메모리 사용량, 빌드, 캐시 저장, 평가, 이전 실행 비용은 차이가 날 수 있다. 재시작 시 기존 PNG와 JSON의 해시·설정·입력을 검증해 재사용한다. 기존 파일럿의 생성 시간도 전체 예상치에 포함한다. 동일 볼륨에 중복 제출하지 않는다.

## 저자 설정과 변경점

공통으로 SDXL base 1.0, FP16, 1024×1024, seed 42, 케이스당 1장이다. 고정 예시와 품질 수식어를 원본 target_prompt로 교체하고 각 예시의 negative prompt는 유지한다. 저장소별 ip_adapter를 고정 커밋에서 그대로 가져온다. 모델·토크나이저 리비전은 코드의 REVISIONS에 고정한다.

- [InstantStyle](https://github.com/instantX-research/InstantStyle/blob/6b40588e263c958653353ec24eb7eb990cfa3da7/infer_style.py)과 ip-style은 IPAdapterXL, scale 1, CFG 5, 30 steps다. target_blocks는 각각 up_blocks.0.attentions.1과 block이다. 원본에서 반환값을 버리는 512 resize는 적용하지 않는다.
- [MaskST](https://github.com/LinLLLL/MaskST/blob/2674b3c27a75ef632606b6799d0b211d445027fc/infer_v1_sdxl.py)는 AutoIPAdapterZSXL, 256×256 참조, CFG 7.5, 30 steps다. CLI 기본 ship, less_condition=False, theta 0.9, seed 12345를 요청대로 공통 문구 “person, animal, plant, or object in the foreground”, True, 0.8, 42로 변경한다. 공통 문구는 저자 StyleShot 예제에 있다. [ZSXL 구현](https://github.com/LinLLLL/MaskST/blob/2674b3c27a75ef632606b6799d0b211d445027fc/ip_adapter/auto_ip_adapter.py)은 neg_content_name을 SDXL로 인코딩하므로 사용하지 않는 외부 LAION 임베딩 계산과 중복 이미지 인코더 로딩을 생략한다. 마스킹 코드는 그대로다.
- [Conceptrol 및 ip-plus](https://github.com/QY-H00/Conceptrol/blob/5a639814e83c87af1d8730c160ca05c1af4a0aeb/demo_sdxl.ipynb)는 RealVisXL V5.0을 SDXL base 1.0으로, seed 1002를 42로 교체한다. 두 방법 모두 저자 custom pipeline, 16 tokens, CFG 기본 6, 50 steps다. ip-plus는 scale 0.6과 시작값 0.0, Conceptrol은 scale 1과 시작값 0.2, global_masking=True와 subjects=[identity_term]을 쓴다. 저자 CLIP 토크나이저의 첫·끝 토큰 사이가 라벨 전체와 일치하지 않거나 잘리면 생성 전에 중단한다.

## 결과

Modal 볼륨 vip-dbpp-sdxl-v1의 방법별 images/{case_id}.png와 같은 이름의 JSON, lane-*.json, checkpoint.json, scores.json, summary.json에 저장한다. 기존 scripts/benchmark_metrics.py의 evaluate를 T4에서 그대로 호출한다. condition은 baseline이고 방법은 디렉터리와 settings.method로 구분한다. Style 세 방법은 csd_eval/evaluate.py의 encode로 평가해 csd/per_image.csv와 csd/run.json에 저장한다. 모델 캐시는 vip-dbpp-sdxl-models-v1이다. 로컬 이미지 다운로드는 없다.
