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


def compare_students(model):
    student1 = get_study_hours("첫 번째 학생 공부 시간(시간): ")
    student2 = get_study_hours("두 번째 학생 공부 시간(시간): ")
    score1 = predict_score(model, student1)
    score2 = predict_score(model, student2)
    print("첫 번째 학생 예상 점수:", score1)
    print("두 번째 학생 예상 점수:", score2)

    if score1 > score2:
        print("첫 번째 학생이", round(score1 - score2, 2), "점 높습니다.")
    elif score2 > score1:
        print("두 번째 학생이", round(score2 - score1, 2), "점 높습니다.")
    else:
        print("두 학생의 예상 점수가 같습니다.")


def main():
    print("=== Student Score Predictor ===")
    try:
        model = joblib.load(MODEL_PATH)
    except FileNotFoundError:
        print("model.joblib이 없습니다. 먼저 python train.py를 실행해 주세요.")
        return

    while True:
        print("\n1. 공부 시간으로 점수 예측")
        print("2. 두 학생의 점수 비교")
        print("3. 종료")
        choice = input("기능 선택: ").strip()

        if choice == "1":
            hours = get_study_hours("공부 시간(시간): ")
            print("예상 시험 점수:", predict_score(model, hours))
        elif choice == "2":
            compare_students(model)
        elif choice == "3":
            print("프로그램을 종료합니다.")
            break
        else:
            print("1~3 중에서 선택해 주세요.")


if __name__ == "__main__":
    main()
