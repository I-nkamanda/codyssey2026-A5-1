# A5-1 가상 금융 데이터에서 신용점수와 연체 위험 예측

과제에서 제공한 생성 규칙으로 만든 1만 건만 사용한다. 실제 금융 심사에 적용하지 않는 교육용 실험이다. 소득, 부채비율, 과거 연체 횟수를 포함한 원본 입력 6개로 신용점수(회귀)와 연체 여부(분류)를 각각 예측했다.

## 재현

검증 환경은 Python 3.12, scikit-learn 1.10.0, pandas 2.2.3, NumPy 2.3.5다.

```bash
python -m pip install -r requirements.txt
python data_gen.py
python train.py
```

`finance_data.csv`에는 명세와 같은 10,000행이 들어 있고 연체 라벨 비율은 12.01%다. `outputs/holdout_predictions.csv`에서 테스트 행별 신용점수 예측과 연체 확률을 확인할 수 있다. CSV와 학습 모델은 Git에서 제외했다. `outputs/overdue_model.pkl`은 전처리를 포함한 학습 완료 Random Forest이며 후속 과제에 쓸 수 있다. 직접 생성한 파일만 같은 패키지 환경에서 읽는다.

## 검증 방법

동일한 행을 시드 42로 훈련 8,000행과 테스트 2,000행으로 나눴다. 분류 라벨 비율을 층화로 맞췄다. 전처리와 모델은 Pipeline 안에서 묶어 교차 검증의 각 훈련 묶음에서만 적합했다. 숫자 열은 중앙값 대치와 표준화를 쓴다. 범주형을 위한 대치·원핫 인코딩 분기도 있으며, 주어진 6개 입력은 모두 수치형이다. 신용점수와 연체 라벨은 두 모델의 입력에서 모두 제외했다.

연체 비교에서 규칙 기준선은 직접 정한 조건 5개의 합산 점수 3 이상을 위험으로 분류하며, AUC는 이 점수로 계산한다. Logistic Regression과 Random Forest는 `class_weight="balanced"`를 사용하고 위험 확률 0.50 이상을 연체로 분류한다. Forest는 조합 6개를 5겹 층화 교차검증으로 비교해 F1 기준으로 선택했다.

| 연체 분류 | 정확도 | 정밀도 | 재현율 | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| 규칙 기준선 | 0.8070 | 0.3492 | 0.7042 | 0.4669 | 0.8384 |
| Logistic Regression | 0.8785 | 0.4965 | 0.8750 | 0.6335 | 0.9505 |
| Random Forest | 0.8990 | 0.5559 | 0.7875 | 0.6517 | 0.9387 |

Random Forest가 임계값 0.50에서 가장 높은 F1을 기록했다. Logistic Regression은 연체 사례를 더 많이 검출했고 전체 확률 순위의 AUC가 높았다. 이 차이는 지표와 운영 목적에 따라 해석할 수 있다.

| 신용점수 회귀 | 선택 Alpha | RMSE | MAE | R² |
|---|---:|---:|---:|---:|
| Ridge | 1 | 30.126 | 23.933 | 0.8612 |
| Lasso | 0.1 | 30.128 | 23.930 | 0.8612 |

두 회귀 모델은 Alpha 0.01, 0.1, 1, 10, 100을 5겹 교차검증으로 비교했다. 테스트 예측값을 0~1000점으로 제한했다. Forest의 불순도 기준 중요도는 연 소득 46.7%, 최근 연체 횟수 20.7%, 부채비율 17.0% 순이다. 이는 생성식에 들어간 변수와 일치하며 인과성이나 실제 평가 기준을 뜻하지 않는다.

- [분류 ROC 곡선과 혼동행렬](reports/classification.png)
- [Ridge·Lasso 계수 변화](reports/regularization.png)
- [Forest 변수 중요도](reports/feature_importance.png)
- [측정값 JSON](reports/metrics.json)
- [학습 문서](study/learning-guide.md) · [동료평가 자료](study/peer-review-slides.pdf)
