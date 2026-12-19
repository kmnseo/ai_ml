# 스쿼트 자세 오류 분류와 음성 피드백

스쿼트 영상에서 관절(MediaPipe Pose)을 뽑아 자세를 4가지로 분류하고, 고칠 점을 음성으로 알려 준다.

| 클래스 | 폴더 이름 | 음성 피드백 |
|---|---|---|
| 정자세 | `correct` | 잘하고 있습니다. |
| 상체 과다 숙임 | `forward_lean` | 상체를 조금 더 세워보세요. |
| 얕은 스쿼트 | `shallow` | 조금 더 깊이 앉아보세요. |
| 무릎 모임 | `valgus` | 발과 무릎을 더 벌려보세요. |

## 1. 설치

Python **3.10** (Windows 11에서 확인)

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 2. 학습

영상은 올리지 않았다. 키포인트가 들어 있으므로 `p2`부터 실행하면 된다.

```
python scripts/p2_create_dataset.py
python scripts/p3_train_mlp.py
python scripts/p3_train_mlp.py --cv
python scripts/p4_predict.py
python scripts/p6_improve.py
```

| 순서 | 파일 | 하는 일 |
|---|---|---|
| p1 | `p1_create_raw_keypoints.py` | 영상 → 관절 키포인트. **원본 영상이 있어야 하므로 건너뛴다** |
| p1_2 | `p1_2_post_processing.py` | 제공된 후처리 코드. 이 프로젝트는 `p2`가 보간과 특징 계산을 하므로 **건너뛴다** |
| p2 | `p2_create_dataset.py` | 키포인트 → 30fps로 통일 → 관절 각도 등 10개 특징 → 30프레임 창 |
| p3 | `p3_train_mlp.py` | 1D-CNN 학습. `--cv` 교차 검증, `--mlp` 베이스라인 MLP |
| p4 | `p4_predict.py` | 실험 10 모델로 직접 촬영한 테스트 19개 예측 |
| p6 | `p6_improve.py` | 베이스라인 비교, 실험 11(2D 무릎 간격)·12(복합 오류), 최종 모델 저장 |

`p5_review.py`(틀린 클립을 3D로 확인)는 원본 영상이 있어야 한다.

## 3. 데모 실행

새 스쿼트 영상 하나를 넣으면 관절, 예측, 확신도, 음성 피드백이 들어간 영상이 `data/output`에 만들어진다.

```
python scripts/p7_voice_demo.py --video 영상.mp4
```

- 1초보다 긴 영상이어야 하고, 한 번 앉았다 일어나는 영상이 가장 알맞다.
- 음성은 `assets/voice`에 저장된 파일을 쓴다.

## 4. 결과 요약

교차 검증은 사람 단위 5묶음, 시드 3개(42, 43, 44)의 평균이다.

| 모델 | 창 정확도 | 영상 정확도 | 테스트 |
|---|---|---|---|
| 베이스라인 MLP + 관절 좌표 | 63.40% | 62.75% | - |
| MLP + 각도 10개 | 61.31% | 66.01% | - |
| 실험 10: 1D-CNN + 각도 10개 | 64.18% | 67.32% | 8/19 (42.1%) |
| **실험 11: 2D 무릎 간격 추가 (최종 모델)** | **65.49%** | **69.93%** | **9/19 (47.4%)** |
| 실험 12: 복합 오류(다중 라벨), 채택하지 않음 | 54.38% | 57.52% | 6/19 (31.6%) |

- 테스트는 학습에 없는 2명을 직접 촬영한 영상 19개다.
- 최종 모델은 정면 영상을 무릎 모임으로 예측하는 경향이 남아 있어, 정자세 5개를 모두 틀렸다.
- 실험 12는 복합 오류 6개 중 4~5개를 정확히 찾았지만, 오류가 하나인 영상의 정확도가 크게 떨어져 채택하지 않았다.

## 데이터

- 학습 영상 51개: 유튜브 36, Pexels 4, [Dual-View](https://github.com/nihar787airobotics/squat_dataset_publication) 11
- 원본 링크와 사용한 구간: `data/youtube_sources.csv`
- `data/raw_keypoints` 학습, `data/test_keypoints` 테스트, `data/multi_keypoints` 복합 오류
- 폴더 이름이 라벨이다. 복합 오류의 라벨은 `p6_improve.py`의 `MULTI_TRAIN`에 있다.
