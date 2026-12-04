# Student Score Predictor

공부 시간에 따른 시험 점수를 예측하는 간단한 터미널 기반 회귀 프로젝트입니다.

## 데이터 출처

이 프로젝트는 Kaggle의 공개 데이터셋인 [Student Study Hours](https://www.kaggle.com/datasets/himanshunakrani/student-study-hours)를 참고하여 정리한 소규모 예제 데이터를 사용합니다.

> 참고: 제공된 데이터셋에는 원본 공개 데이터의 핵심 입력인 공부 시간과 시험 점수만 포함합니다.

## 기능

1. 공부 시간을 입력하면 예상 시험 점수 출력
2. 두 학생의 공부 시간으로 예상 점수 비교
3. 공부 시간을 늘렸을 때 예상 점수 변화 확인

## 실행 방법

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train.py
python app.py
```

## 모델

- Linear Regression
- Decision Tree Regressor
- 학습 데이터 80%, 테스트 데이터 20%
- 평가 지표: R², MAE, RMSE
- 최종 모델은 `model.joblib`에 저장됩니다.
