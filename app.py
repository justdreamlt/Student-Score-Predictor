import joblib
import pandas as pd

MODEL_PATH = "model.joblib"


def predict_score(model, study_hours):
    data = pd.DataFrame({"study_hours": [study_hours]})
    score = float(model.predict(data)[0])
    return max(0, min(100, round(score, 2)))


def get_study_hours(prompt):
    while True:
        try:
            value = float(input(prompt))
            if value >= 0:
                return value
            print("0 이상의 시간을 입력해 주세요.")
        except ValueError:
            print("숫자를 입력해 주세요.")


def main():
    print("=== Student Score Predictor ===")
    try:
        model = joblib.load(MODEL_PATH)
    except FileNotFoundError:
        print("model.joblib이 없습니다. 먼저 python train.py를 실행해 주세요.")
        return

    while True:
        print("\n1. 공부 시간으로 점수 예측")
        print("2. 종료")
        choice = input("기능 선택: ").strip()

        if choice == "1":
            hours = get_study_hours("공부 시간(시간): ")
            print("예상 시험 점수:", predict_score(model, hours))
        elif choice == "2":
            print("프로그램을 종료합니다.")
            break
        else:
            print("1~2 중에서 선택해 주세요.")


if __name__ == "__main__":
    main()
