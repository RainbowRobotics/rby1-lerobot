# π0.5 · GR00T LeRobot 전환 테스트 안내

`rby1-openpi`와 `rby1-gr00t` 대신 LeRobot 0.7.1과 이 저장소의 플러그인만으로 π0.5와 GR00T N1.7을 쓸 수 있는지 확인하는 절차다. 알고 싶은 것은 하나다. **같은 RB-Y1 데이터로 학습했을 때 포크만큼 잘 동작하는가?**

1단계는 로봇도 GPU도 필요 없다. 2단계는 GPU, 3단계는 로봇이 필요하다. TensorRT 가속은 선택이고 [따로 적었다](#tensorrt로-실행하기-선택).

## 이미 확인한 것과 부탁하는 것

| 항목 | 상태 |
|---|---|
| π0.5, GR00T N1.7 추론과 LIBERO 시뮬레이션 | 확인 |
| GR00T 이미지 전처리가 `rby1-gr00t`와 같은가 | 확인. RB-Y1 실제 프레임에서 픽셀까지 같다(색상 변형 제외) |
| 정책 서버 → Zenoh → `lerobot-rollout` → RB-Y1 플러그인 | 가짜 SDK와 합성 카메라로 확인 |
| 서버가 죽었을 때 | 가짜 SDK로 확인. [아래 주의](#서버가-끊기면) 참고 |
| TensorRT로 변환한 정책 서버 | 데스크톱 GPU와 가짜 SDK로 확인. Jetson은 **미확인** |
| 상태와 action 정규화가 포크와 같은가 | **미확인** |
| 같은 데이터로 학습했을 때의 성능 | **부탁** (2, 3단계) |
| 실제 로봇 동작 | **부탁** (3단계) |

## 1단계: 설치 확인 (로봇, GPU 없음)

Linux, Python 3.12 이상, [uv](https://docs.astral.sh/uv/)가 필요하다.

```bash
git clone -b feat/lerobot-vla-poc https://github.com/RainbowRobotics/rby1-lerobot.git
cd rby1-lerobot
uv venv --python 3.12
source .venv/bin/activate
uv pip install 'lerobot[core_scripts,training,remote,groot,pi]==0.7.1' \
  -e lerobot-robot-rby1 -e lerobot-teleoperator-rby1 -e lerobot-policy-rby1 \
  -e tests/fakes/lerobot-camera-fakecam
```

```bash
python scripts/verify_policy_plugin.py
```

```bash
scripts/verify_remote_inference.sh
```

첫 명령은 `PASS` 7줄, 둘째 명령은 `PASS` 8줄이 나오면 성공이다. 합쳐서 약 3분 걸린다. 둘째 명령은 작은 임의 가중치 모델을 학습하고 서버로 띄워 가짜 로봇에 연결한 뒤 서버를 강제로 종료한다. 실제 로봇에는 연결하지 않는다.

## 2단계: 기존 체크포인트와 녹화 데이터 (GPU)

아래는 RB-Y1 양팔 16차원 π0.5 체크포인트 기준이다. 16 GB GPU에서 확인했다. π0.5 토크나이저(`google/paligemma-3b-pt-224`)는 Hugging Face에서 사용 조건에 동의하고 `hf auth login`을 해야 받을 수 있다.

`<checkpoint>`와 `<dataset>`은 로컬 폴더다.

**1. 관절 이름을 바꾼다.** 플러그인 0.1.x 시절 데이터는 관절 이름이 `right_arm_0`이고 지금은 `right_arm_0.pos`다. 이름이 다르면 정책 서버가 연결을 거부한다. 원본은 바뀌지 않는다.

```bash
rby1-profile convert-checkpoint --checkpoint <checkpoint> --out <converted>
```

이름에 이미 `.pos`가 있으면 건너뛰고 원본을 그대로 쓴다.

**2. 예측을 녹화된 동작과 비교한다.**

```bash
python scripts/eval_trt_real_data.py --checkpoint <converted> --dataset <dataset> --eager
```

`model` 열(예측 오차)이 `hold still` 열(가만히 있을 때의 오차)보다 뚜렷하게 작아야 한다. 공개 체크포인트 `kaiseong/pi05_rby1_flower_0626_lerobot`에서는 팔 관절이 0.008~0.023 rad, 가만히 있을 때는 0.019~0.158 rad였다. 학습에 쓴 데이터라면 새 상황에서의 성능은 알 수 없다.

**3. 서버로 띄워 가짜 로봇에 연결한다.**

```bash
scripts/verify_remote_inference.sh <converted> <dataset> "<학습에 쓴 작업 문장>"
```

`compile_model: true`인 π0.5는 첫 서버 시작에 약 6분 30초, 다시 시작할 때 약 2분 걸렸다(RTX 5070 Ti). 멈춘 것이 아니다.

`rby1-openpi`나 `rby1-gr00t`로 학습한 체크포인트를 LeRobot 형식으로 옮기는 방법은 확인하지 않았다. 이 단계에는 LeRobot으로 학습한 체크포인트를 쓴다.

## TensorRT로 실행하기 (선택)

성능(성공률) 비교를 PyTorch로 먼저 끝낸 뒤에 쓴다. 두 가지를 동시에 바꾸면 차이의 원인을 알 수 없다. NVIDIA GPU가 필요하다.

**1. 별도 환경에 설치한다.** 확인한 버전은 torch 2.14.1, torch-tensorrt 2.14.0, TensorRT 11.1이다. 1단계 환경은 torch 버전이 다르므로 그대로 두고 새로 만든다.

```bash
uv venv --python 3.12 .venv-trt
source .venv-trt/bin/activate
uv pip install --torch-backend cu130 'lerobot[core_scripts,training,remote,groot,pi]==0.7.1' \
  -e lerobot-robot-rby1 -e lerobot-teleoperator-rby1 -e lerobot-policy-rby1 \
  -e tests/fakes/lerobot-camera-fakecam torch==2.14.1 torch-tensorrt==2.14.0
```

**2. PyTorch와 결과가 같은지 본다.** 2단계의 비교 명령에서 `--eager`만 뺀다.

```bash
python scripts/eval_trt_real_data.py --checkpoint <converted> --dataset <dataset>
```

`trt-eager` 열(TensorRT와 PyTorch의 차이)이 `eager-rec` 열(PyTorch의 예측 오차)보다 훨씬 작아야 한다.

**3. TensorRT 서버를 가짜 로봇에 연결한다.**

```bash
scripts/verify_remote_inference.sh --tensorrt <converted> <dataset> "<학습에 쓴 작업 문장>"
```

실제 로봇에서는 `lerobot-policy-server` 자리에 `python scripts/serve_tensorrt.py`를 쓴다. 나머지 인자와 로봇 쪽 명령은 같다.

```bash
python scripts/serve_tensorrt.py --config_path=server.yaml
```

모든 부분이 TensorRT로 변환돼야 서버가 시작된다. 변환에 실패하면 PyTorch로 몰래 바꿔 실행하지 않고 오류로 끝난다.

### 엔진 캐시

엔진은 처음 한 번만 만들고 `~/.cache/rby1-lerobot/tensorrt`에 저장한다. π0.5는 위 세 명령이 같은 엔진을 함께 쓴다. GR00T는 비교 명령과 서버의 문장 길이가 달라 일부를 따로 만든다.

| RTX 5070 Ti, 모델을 읽은 뒤 엔진 준비까지 | 처음 | 캐시 사용 |
|---|---:|---:|
| π0.5 (카메라 3대) | 84초 | 41초 |
| GR00T N1.7 (카메라 2대) | 92초 | 29초 |

모델을 읽는 시간은 별도다. π0.5는 약 1분 30초였다.


- 가중치, 입력 크기(카메라 수와 해상도, 문장 길이), 변환 옵션, 패키지 버전, GPU 중 하나라도 바뀌면 새로 만든다. 옛 엔진을 잘못 쓰지 않으므로 직접 지울 필요가 없다.
- 두 프로세스가 같은 엔진을 동시에 요청하면 하나만 만들고 다른 하나는 기다린다.
- 손상된 파일은 버리고 다시 만든다.
- 오래된 엔진은 자동으로 지우지 않는다. π0.5 하나가 5.7 GB다. 디스크가 부족하면 폴더를 지운다.
- 위치는 `--engine-cache <폴더>`로 바꾸고, `--no-engine-cache`로 끈다. 엔진에는 모델 가중치가 들어 있으므로 체크포인트처럼 다룬다.

### 제한

- GR00T는 작업 문장의 최대 길이가 고정된다. 기본은 64토큰이고 `--task-tokens`로 늘린다. 더 긴 문장은 오류가 난다.
- `chunk` 방식만 지원한다(RTC 미지원).
- `compile_model`은 자동으로 끈다. RTX 5070 Ti에서 π0.5의 서버 응답 시간은 TensorRT 약 98 ms, `torch.compile` 약 100 ms로 거의 같았다. 데스크톱 GPU에서 TensorRT의 이점은 속도보다 짧은 첫 시작 시간이다.

## GR00T를 같은 조건으로 학습하기

LeRobot의 기본값은 `rby1-gr00t`의 `rby1_finetune.sh`와 다르다. 특히 crop 비율이 0.95와 1.0으로 다르다. 비교하려면 아래처럼 맞춘다.

```bash
lerobot-train --policy.type=rby1_groot --policy.base_model_path=nvidia/GR00T-N1.7-3B \
  --policy.vlm_processor_path=Qwen/Qwen3-VL-2B-Instruct \
  --policy.letter_box_transform=true --policy.shortest_image_edge=256 --policy.crop_fraction=1.0 \
  --policy.push_to_hub=false --dataset.repo_id=<hf_user>/<dataset> \
  --dataset.image_transforms.enable=true --dataset.image_transforms.max_num_transforms=1 \
  --dataset.image_transforms.tfs='{"jitter": {"type": "ColorJitter", "kwargs": {"brightness": 0.3, "contrast": 0.4, "saturation": 0.5, "hue": 0.08}}}'
```

- 포크에서 `rby1m_config_relative.py`를 썼다면 `--policy.use_relative_actions=true --policy.relative_exclude_joints='["gripper"]'`를 더한다.
- 학습 step 수, batch 크기, learning rate도 포크와 같게 준다.
- 색상 변형은 범위만 같다. 구현이 달라 결과 픽셀은 같지 않다.
- 실제 크기 GR00T를 이 명령으로 끝까지 학습해 보지는 않았다. 작은 임의 가중치 모델로 2 step만 확인했다.

## 3단계: 실제 로봇

먼저 정할 것:

- [ ] 작업 하나와 시험 횟수. 횟수가 적으면 작은 차이는 알 수 없다. 20회 중 18회 성공이면 95% 신뢰구간이 70~97%다
- [ ] 포크보다 성공률이 몇 %p까지 낮아도 되는가
- [ ] 비상정지 담당자와 작업 공간

정책 서버는 GPU 장비에서, `lerobot-rollout`은 UPC에서 실행한다. 명령은 [README의 Remote inference](../README.md#remote-inference)에 있다. 첫 실행은 이렇게 한다.

- `--return_to_initial_position=false`를 붙인다. 이유는 아래에 있다.
- `--robot.profile_in=<dataset>`으로 녹화한 로봇과 설정이 같은지 확인한다. 프로필이 없는 옛 데이터라면 모델, 버전, 그리퍼 방향(1.0 = 열림)을 사람이 확인한 뒤 `--semantics`를 직접 준다.
- 비상정지를 손에 든 채 짧은 `--duration`으로 시작한다.

### 서버가 끊기면

가짜 SDK에서 서버를 강제로 종료했을 때의 동작이다. 실제 로봇에서는 확인하지 않았다.

1. 이미 받은 action을 약 1초 동안 마저 실행한다. **즉시 멈추지 않는다.**
2. 마지막 자세를 유지한다(hold).
3. 기본 설정에서는 **3초 동안 연결 당시의 자세로 돌아간다.** 충돌은 검사하지 않는다. π0.5 시험에서는 관절이 최대 2.4 rad 움직였다.
4. 연결을 끊고 오류로 종료한다.

`--return_to_initial_position=false`는 3번을 없앤다. 1번은 남으므로 비상정지를 대신하지 못한다. 연결을 끊은 뒤 로봇이 자세를 유지하는지는 실제 로봇에서 확인해야 한다.

## 결과로 알려 줄 것

- 1단계 출력. 실패하면 화면에 나온 로그 폴더
- 2단계의 관절별 오차 표와 GPU 이름. TensorRT를 썼다면 그 표와 서버 로그의 `TensorRT engines ready` 줄
- 3단계의 포크와 LeRobot 각각의 성공 횟수/시도 횟수, 실패한 모습
- 쓴 데이터셋, 체크포인트, 학습 명령
