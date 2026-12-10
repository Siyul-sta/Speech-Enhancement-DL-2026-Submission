# MP-SENet 저 SNR 증강 실험

2026-12-10에 수행한 저 SNR 광대역 증강 실험의 가중치와 오프라인 추론 코드입니다. 공식 제출 태그는 [submission-v2.1](https://github.com/Siyul-sta/Speech-Enhancement-DL-2026-Submission/tree/submission-v2.1)입니다.

## 실험 결과

| 독립 RAVDESS 평가 | 파일 수 | 대조군 PESQ-WB | 저 SNR군 PESQ-WB |
| --- | ---: | ---: | ---: |
| −3·3 dB | 28 | 2.6334 | 2.6335 |
| 15 dB | 14 | 3.8268 | 3.8261 |
| 전체 | 42 | 3.0312 | 3.0310 |

7화자의 별도 음성에 새 잡음을 합성한 데이터에서 한 번 평가했습니다. 저 SNR 차이는 +0.00007이었고 사전 기준 +0.02에 미달했습니다. 이 표는 로컬 독립 평가 결과입니다.

같은 PESQ-aware MP-SENet 체크포인트에서 시작해 Fit 795개, seed 20261210, LR 5e-6, torch-PESQ 손실 가중치 0.1로 각 군을 795회 업데이트했습니다. 저 SNR군의 변경은 백색·광대역 잡음 증강 중 46회에서 목표 SNR을 15 dB 낮춘 것입니다. 외부 RAVDESS 음성은 평가지표 계산에만 사용했습니다. [RAVDESS 배포 출처](https://smartlaboratory.org/resources/speech-song-database-ravdess/)

기본 추론은 기존 앙상블 출력에 `0.25 × (학습 MP-SENet 출력 − 기존 MP-SENet 출력)`를 더하고 필요할 때 피크를 0.99로 제한합니다. 기존 앙상블은 명령에 `--model champion`을 붙여 실행할 수 있습니다. 아래의 기존 Validation 수치는 원래 제출 앙상블의 기록입니다.

## 설치 및 실행

태그와 GRE-Net 서브모듈을 함께 내려받습니다. GRE-Net 서브모듈에는 이 제출본이 사용하는 6.4 MB DNS 가중치가 들어 있습니다. GitHub의 소스 ZIP에는 서브모듈 내용이 들어 있지 않으므로 아래 clone 명령을 사용하세요.

```bash
git clone --branch experiment-low-snr-dec10 --depth 1 https://github.com/Siyul-sta/Speech-Enhancement-DL-2026-Submission.git
cd Speech-Enhancement-DL-2026-Submission
git -c submodule.recurse=false submodule update --init --depth 1 -- vendor/gre-net
python -m venv .venv
```

Windows PowerShell에서 `.\.venv\Scripts\Activate.ps1`, Linux/macOS에서 `source .venv/bin/activate`로 환경을 활성화합니다. 검증 환경은 Windows, Python 3.13, PyTorch 2.11.0 CPU입니다.

```bash
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
python run_inference.py --input_dir input --output_dir output --device cpu
```

CUDA 지원 PyTorch가 설치된 환경에서는 같은 명령의 장치 옵션으로 `--device cuda`를 지정할 수 있습니다. 전체 점수는 CPU에서 검증했습니다.

위 명령은 추론에 필요한 GRE-Net만 초기화합니다. 모델과 의존성을 설치한 이후에는 네트워크 연결 없이 추론할 수 있습니다.

## 입출력

- `input/`의 모든 WAV를 읽고 `output/` 바로 아래에 파일당 하나의 PCM 16-bit WAV를 같은 이름으로 씁니다.
- 각 파일의 샘플링 주파수, 채널 수, 샘플 수를 그대로 유지합니다. 챌린지 입력은 16 kHz, 모노, 48,000샘플입니다.
- 추론에 Noisy WAV와 제출 시 고정한 가중치 및 설정만 사용합니다. 실행 전 `output/`은 WAV가 없는 폴더여야 합니다.

## 모델과 선택 근거

각 모델의 파형을 먼저 부드러운 주파수 마스크로 나눠 합칩니다. 이후 512-point Hann STFT의 주파수별 진폭을 세 모델의 가중 산술평균 방향으로 50% 보정하고, 1차 앙상블의 위상을 유지합니다.

| 중심 대역 | MP-SENet | GRE-Net | ZipEnhancer |
| --- | ---: | ---: | ---: |
| 0–500 Hz | 0.50 | 0.25 | 0.25 |
| 500–3,000 Hz | 0.25 | 0.25 | 0.50 |
| 3,000–8,000 Hz | 0.25 | 0.25 | 0.50 |

500 Hz와 3,000 Hz 경계에서는 각각 350–650 Hz와 2,600–3,400 Hz의 코사인 전이 구간을 사용합니다. 원래 앙상블의 결합 설정은 Train 캘리브레이션 68쌍으로 선택했습니다. 기준 앙상블의 세 가중치는 공개 사전학습 모델입니다. MP-SENet 가중치의 247개 텐서는 공식 DNS 초기 가중치와 값이 모두 같습니다.

## 기존 제출 앙상블의 Validation 성능

| 비교 | 개수 | PESQ-WB | SNR (dB) |
| --- | ---: | ---: | ---: |
| Noisy 입력 | 164 | 1.3947 | 9.6341 |
| 이전 태그의 MP-SENet 단일 모델 | 164 | 3.2325 | 19.5506 |
| 이번 앙상블의 PCM16 재현 평가 | 164 | 3.2803 | 18.4169 |

연구 당시 앙상블의 부동소수점 출력에서 평균 PESQ-WB는 3.2802367, SI-SDR은 18.3922 dB, STOI는 0.959888이었습니다. 새 결합 코드에 기존 세 모델의 Validation 예측을 입력해 164개 모두 기존 부동소수점 파형과 일치함을 확인하고, PCM16 WAV로 저장해 다시 채점했습니다. Noisy 입력부터 실행한 별도 확인에서도 기존 파형과의 최대 차이는 약 0.00000009였습니다. [PCM16 평가 기록](docs/validation_replay.json) 지표는 파일별로 계산한 후 동일 가중치로 평균했습니다. 히든 테스트 성적은 조교 평가로 산정됩니다.

## 가중치 및 출처

| 모델 | 가중치 | 출처 |
| --- | --- | --- |
| 저 SNR MP-SENet | `checkpoints/mp_low_snr_dec10.pt` | 이 실험의 795-step 체크포인트 |
| MP-SENet DNS | `checkpoints/mp_dns_epoch0.pt` | [공식 코드와 DNS 가중치](https://github.com/yxlu-0102/MP-SENet/tree/89932cfe90d1dacb8e170e4a331d762462c21792), MIT |
| GRE-Net DNS | `vendor/gre-net/checkpoints/g_dns_best` | [공식 저장소의 고정 커밋](https://github.com/wangchengzhong/GRE-Net/tree/562a782a0bc655b5d58ab50c3f231589abb59494), Git 서브모듈 |
| ZipEnhancer | `checkpoints/zipenhancer/pytorch_model.bin` | [공식 ModelScope 배포](https://modelscope.cn/models/iic/speech_zipenhancer_ans_multiloss_16k_base), Apache-2.0 |

`checkpoints/champion-assets.json`에 파일 해시를 기록했습니다. WAV 파일과 평가 원본은 제출 저장소에 넣지 않았습니다. 자세한 검증 범위는 [실험 및 출처 기록](docs/PROVENANCE.md)을 참조하세요.

```bash
python tests/test_champion_recipe.py
python tests/test_low_snr_residual.py
python tests/smoke_test.py
```
