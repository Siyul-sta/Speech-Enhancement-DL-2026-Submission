# 2026 신호 및 시스템 2차 챌린지 — MP-SENet

딥러닝 기반 음성 잡음 제거 제출용 저장소입니다. Noisy WAV만 입력으로 사용하며, 학습된 가중치와 설정을 저장소에 포함합니다. 추론 중 외부 데이터나 네트워크 다운로드는 필요하지 않습니다.

## 1. 실행 방법

Python 3.13.5 / PyTorch 2.10.0 CPU 환경에서 추론 확인. GPU는 선택 사항입니다. 새 환경에서 다음 명령을 실행합니다.

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
source .venv/bin/activate
```

```bash
python -m pip install -r requirements.txt
python run_inference.py --input_dir input --output_dir output --device cpu
```

`input/`에 WAV를 넣고 실행합니다. 기본 가중치는 `checkpoints/mp_senet_ft_best.pt`, 설정은 `checkpoints/config.json`입니다. GPU를 사용하려면 CUDA 지원 PyTorch를 설치한 환경에서 `--device cuda`를 지정합니다. 출력 폴더는 WAV가 없는 상태여야 합니다. 기존 출력은 자동 삭제하지 않습니다.

## 2. 입출력

- 평가 입력: 16 kHz, 모노, 48,000 samples (3초).
- 하위 폴더에 있는 WAV도 읽고, `output/` 바로 아래 같은 파일명으로 저장합니다. 대소문자를 무시한 중복 파일명은 오류로 처리합니다.
- 모든 출력 WAV의 샘플링 주파수, 채널 수, 샘플 수를 입력과 일치시킵니다. 평가 규격 외의 오디오도 채널별 처리 및 리샘플링으로 형식을 유지하도록 구현했습니다.
- 출력 형식: PCM 16-bit WAV. Clean 음성, 잡음 참조 데이터, 히든 테스트 정답을 추론에 사용하지 않습니다.

## 3. 알고리즘

```mermaid
flowchart TD
  A[Noisy WAV] --> B[Energy normalization / STFT]
  B --> C[Compressed magnitude and phase]
  C --> D[Dense Encoder]
  D --> E[Time-Frequency Transformer x4]
  E --> F[Magnitude Mask Decoder]
  E --> G[Phase Decoder]
  F --> H[Inverse STFT]
  G --> H
  H --> I[Restore energy / peak limiting]
  I --> J[Enhanced WAV]
```

STFT로 크기와 위상 스펙트럼을 분리하고, Dense Encoder 및 시간-주파수 Transformer로 특징을 추출합니다. 크기 마스크와 위상을 병렬 추정한 후 역 STFT로 파형을 복원합니다. 기존 가중치와 신경망 계산 경로를 유지했습니다.

## 4. 학습 설정과 가중치 선정

기존 제출 ZIP의 README에 기록된 학습 정보: Challenge Train 1,296쌍 + dynamic noise mixing; MP-SENet 사전학습 가중치 `best_ckpt/g_best_dns`로 초기화하여 fine-tuning; 제출 가중치는 Epoch 12로 기록되어 있습니다. 기존 README의 검증 결과를 아래에 옮겼습니다.

| 모델 | Validation 개수 | PESQ-WB | SNR (dB) |
|---|---:|---:|---:|
| MP-SENet fine-tuned (Epoch 12, 기존 기록) | 164 | 3.2325 | 19.5506 |

가중치 선택은 기존 기록에 따라 유지했습니다. Validation 원본 WAV, 비교 실험 로그 및 학습 코드가 첨부 ZIP에 없어 재측정이나 다른 epoch와의 비교는 수행하지 않았습니다. 설정 JSON의 값과 실제 학습 적용값이 동일한지는 원본 학습 로그로 확인해야 합니다. 상세 출처 및 검증 범위는 `docs/PROVENANCE.md`를 참조하세요.

## 5. 검증

```bash
python tests/smoke_test.py
```

이 테스트는 합성 WAV로 실제 가중치 로딩, 추론, 파일명과 오디오 형식을 검사합니다. 실제 음성의 PESQ/SNR 평가와는 별개입니다. 가중치의 SHA-256은 `checkpoints/SHA256SUMS.txt`에 기록합니다. 9,124,718 bytes의 가중치이므로 일반 Git으로 배포할 수 있습니다.

## 6. 출처

- MP-SENet: https://github.com/yxlu-0102/MP-SENet (MIT License, 원저작권 고지는 LICENSE 참고)
- Lu, Ai, Ling (2023), *MP-SENet: A Speech Enhancement Model with Parallel Denoising of Magnitude and Phase Spectra*, Interspeech, 3834–3838.
- Lu, Ai, Ling (2025), *Explicit estimation of magnitude and phase spectra in parallel for high-quality speech enhancement*, Neural Networks 189, 107562.

## 7. 제출 정보

팀명 및 제출 회차는 런어스 제출 시 실제 정보로 기재합니다. 해당 제출의 정확한 버전은 `git rev-parse HEAD` 또는 태그 `submission-v1`으로 확인합니다. AI 활용 내역서는 매 제출마다 별도 작성하여 런어스에 비밀글로 제출합니다.
