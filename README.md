# 항정살 · Subband v4 음성 잡음 제거

2026 신호 및 시스템 2차 챌린지 제출용 추론 코드입니다. 입력은 Noisy WAV이며, 추론에는 이 저장소에 포함된 가중치 3개를 사용합니다.

## 설치 및 추론

Python 3.13을 사용합니다. 다음 명령은 Windows CPU 기준입니다.

```powershell
git clone --branch submission-subband-v4 --depth 1 https://github.com/Siyul-sta/Speech-Enhancement-DL-2026-Submission.git
cd Speech-Enhancement-DL-2026-Submission
python -m venv .venv
.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe run_inference.py --input_dir input --output_dir output --device cpu
```

설치를 마친 뒤 `input/`에 WAV를 넣고 빈 `output/`을 사용합니다. 각 입력의 파일명, 샘플링 주파수, 채널 수, 샘플 수를 유지하고 출력은 `output/` 바로 아래에 PCM 16-bit WAV로 저장합니다. 챌린지 입력은 16 kHz, 모노, 48,000샘플입니다. 하위 폴더에 있는 WAV도 읽으므로 전체 입력에서 파일명이 고유해야 합니다. 가중치 다운로드나 학습 작업 없이 추론합니다.

CUDA에 맞는 PyTorch 2.11.0으로 설치한 환경에서는 `--device cuda`를 사용할 수 있습니다. 가중치의 해시는 [SHA256SUMS.txt](checkpoints/SHA256SUMS.txt)에 있습니다. 사용자 데이터 없이 입출력 확인을 하려면 `.venv\Scripts\python.exe tests/smoke_test.py`를 실행합니다.

## 모델과 가중치

1. TF-Locoformer와 MP-SENet이 Noisy 입력을 각각 복원합니다. TF-Locoformer는 제출용 ZIP에 기록된 미세조정 가중치 60%와 DNS-2020 사전학습 가중치 40%를 합친 모델입니다. MP-SENet은 DEMAND 잡음으로 미세조정된 모델입니다.
2. 1 kHz와 4 kHz를 기준으로 주파수 대역을 나눠 두 파형의 복소 스펙트럼을 raised-cosine 전이로 결합합니다. 저·중·고역의 TF-Locoformer 비율은 각각 0.85, 0.70, 0.80입니다.
3. 시간·주파수 해상도를 대역별로 다르게 둔 작은 잔차 모델로 복소 STFT를 보정합니다. 저·중·고역의 FFT 크기는 1,024, 512, 256입니다. 최종 파형에서 피크를 제한합니다.

가중치는 `checkpoints/`에 있습니다. 첨부 ZIP의 원본 가중치를 사용했고, SHA-256 값은 그대로입니다. 원본 ZIP SHA-256은 `96d8660179fa3bc08444169dfd7114ace81ebb0cf8de907a5375414701e2598d`입니다. ZIP에 기재된 학습 데이터는 챌린지 Train 1,296쌍과 Train 잔차·DEMAND 잡음의 동적 혼합입니다. 사용된 DEMAND 녹음 목록, 세부 학습 설정 및 사전학습 소스의 정확한 커밋은 원본 ZIP에 명시되지 않았습니다. 이 제출 패키징 단계에는 추가 학습을 수행하지 않았습니다.

## Validation 및 모델 선택

| 모델 | 챌린지 Validation 164개 PESQ-WB | 평균 SNR |
| --- | ---: | ---: |
| 기존 `submission-v2.1` · 공개 태그의 출력 PCM WAV | 3.2803 | 18.4169 dB |
| Subband v4 · 첨부 ZIP README 기록 | 3.4606 | 원본 미기록 |

같은 Validation에서 점수를 보기 전에 seed 20261210으로 추출한 24개를 비교했습니다. PESQ-WB와 SNR은 PCM 16-bit WAV에 대해 파일별로 계산한 산술평균입니다. 기존 제출본에는 이전 전체 평가에서 대조한 출력 캐시를 사용했습니다.

| 모델 | Validation 24개 PESQ-WB | 평균 SNR |
| --- | ---: | ---: |
| 기존 제출본 | 3.2486 | 19.13 dB |
| Subband v4 | **3.3888** | 7.64 dB |
| 변화 | +0.1403 | -11.49 dB |

Subband v4는 이 표에서 순위 지표인 PESQ-WB가 높았고 SNR은 낮았습니다. 동일한 모델을 고정해 비교했으며, Validation 결과에 따라 가중치나 결합 비율을 다시 조정하지 않았습니다.

이미 고정한 RAVDESS 음성 7명과 합성 잡음으로 만든 42개 케이스에서 세 후보를 같은 입력으로 비교했습니다. 출력 파형의 평균 PESQ-WB는 기존 제출본 3.0212, 저 SNR 연구본 3.0310, Subband v4 **3.0910**이었습니다. Subband v4의 실제 PCM 16-bit 출력은 3.0906이었습니다. 입력 SNR −3/3 dB의 28개에서 2.6166, 2.6335, 2.7181로 차이가 더 컸습니다. 15 dB에서는 점수가 비슷했습니다. 이 두 비교와 별도로 조교의 비공개 히든 테스트 결과가 집계됩니다.

## 출처

- [TF-Locoformer · MERL](https://github.com/merlresearch/tf-locoformer). DNS-2020 레시피 `egs2/dns_ins20/enh1`, Apache-2.0.
- [MP-SENet · Y.-X. Lu et al.](https://github.com/yxlu-0102/MP-SENet). DNS 초기 가중치 `best_ckpt/g_best_dns`, MIT.
- [DEMAND 환경 잡음](https://zenodo.org/records/1227121). 동적 혼합에 사용했다고 원본 ZIP이 기록한 자료이며, CC BY-SA 3.0입니다. 정확한 녹음별 분할은 원본의 기록으로 확인할 수 없습니다.
- [RAVDESS](https://doi.org/10.5281/zenodo.1188976). 고정 비교에만 사용했습니다. 이 저장소에는 평가용 또는 수강생 음성·잡음 파일이 없습니다.
