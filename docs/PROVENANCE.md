# 학습 자료 및 검증 기록

## 원본 자료

2026-11-29 날짜의 첨부 submission_repo.zip에서 제공된 모델, 설정, 추론 코드를 사용했다. 가중치 파일 자체는 수정하지 않았다. 원본 README에 MP-SENet 및 `best_ckpt/g_best_dns`를 초기 가중치로 사용했다고 기록되어 있다. 정확한 upstream 커밋, 초기 가중치 해시, 사전학습 데이터의 분할, dynamic noise mixing의 구체적 출처/범위, optimizer 및 실제 학습 loss, epoch 비교 기록은 현재 첨부 ZIP에서 확인할 수 없으므로 원래 학습 로그로 보완해야 한다.

설정 JSON에는 다음 값이 포함되어 있다. 이 값들은 배포 설정의 기록이지 실제 학습 로그로 독립 확인된 값은 아니다.

| 설정 | 값 |
|---|---|
| sampling_rate | 16000 |
| n_fft / win_size / hop_size | 400 / 400 / 100 |
| compress_factor | 0.3 |
| dense_channel | 64 |
| num_tsconformers | 4 |
| beta | 2.0 |
| segment_size | 32000 |
| batch_size | 4 |
| learning_rate | 0.0005 |
| adam_b1 / adam_b2 | 0.8 / 0.99 |
| lr_decay | 0.99 |
| seed | 1234 |

## 이번 패키지의 수정

- 기존 가중치, 모델 구조 및 평가 규격의 입력에 대한 STFT/ISTFT 계산을 유지했다.
- WAV를 출력 폴더 바로 아래에 저장하고 중복 파일명, 기존 출력 WAV, 오디오 형식 불일치 및 비정상 수치를 검사한다.
- 추론에 불필요한 pesq, joblib, matplotlib를 지연 import하도록 변경했다.
- 의존성 버전 고정, 안전한 weights_only 체크포인트 로딩, CPU 실행 옵션, 합성 입력 스모크 테스트를 추가했다.

## 검증 결과의 구분

기존 README 기록: Validation 164쌍 / PESQ-WB 3.2325 / SNR 19.5506 dB / Epoch 12. 이는 히든 테스트 점수가 아니며 새 패키지에서 재측정한 점수도 아니다.

이번 검증: 실제 가중치로 CPU 합성 WAV 처리 및 형식 검사. 실제 Validation 재평가, PESQ 계산, 신규 가상환경 의존성 설치 및 GitHub 원격 clone 검증은 수행하지 않았다.
