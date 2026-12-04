import joblib
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


RANDOM_STATE = 42

print("라이브러리 로드 시작", flush=True)
# 1. 공개 데이터셋을 불러옵니다.
df = pd.read_csv("dataset.csv")
print("[데이터 분석]")
print("전체 데이터 개수:", len(df))
print("열 이름:", df.columns.tolist())
print("처음 5개 데이터:")
print(df.head())
print("결측치 개수:")
print(df.isnull().sum())

# 2. 결측치가 있는 행과 중복 데이터를 제거합니다.
df = df.dropna()
df = df.drop_duplicates()

# 공부 시간과 시험 점수를 입력 변수와 예측 대상으로 나눕니다.
X = df[["study_hours"]]
y = df["exam_score"]

# 3. 데이터의 80%는 학습에, 20%는 테스트에 사용합니다.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
)

print("\n[모델 비교]")

models = {
    "Linear Regression": (
        LinearRegression(),
        {"fit_intercept": [True, False]},
    ),
    "Decision Tree": (
        DecisionTreeRegressor(random_state=RANDOM_STATE),
        {"max_depth": [2, 3, 4], "min_samples_leaf": [1, 2]},
    ),
}

results = []
best_model = None
best_r2 = -float("inf")

for name, (model, params) in models.items():
    # 간단한 교차 검증과 하이퍼파라미터 튜닝을 수행합니다.
    search = GridSearchCV(model, params, cv=3, scoring="r2")
    search.fit(X_train, y_train)

    predictions = search.predict(X_test)
    r2 = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5

    results.append((name, r2, mae, rmse))
    print(name)
    print("최적 파라미터:", search.best_params_)
    print("R²:", round(r2, 4))
    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))

    if r2 > best_r2:
        best_r2 = r2
        best_model = search.best_estimator_

print("\n[최종 결과]")
for name, r2, mae, rmse in results:
    print(f"{name}: R²={r2:.4f}, MAE={mae:.4f}, RMSE={rmse:.4f}")

print("R² 0.8 이상 달성:", "예" if best_r2 >= 0.8 else "아니오")

# 성능이 좋은 모델과 전처리 결과를 최종 모델로 저장합니다.
joblib.dump(best_model, "model.joblib")
print("모델 저장 완료: model.joblib")
