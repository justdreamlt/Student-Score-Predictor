import joblib
import os
import pandas as pd


# NumPy와 BLAS 라이브러리가 불필요한 많은 스레드를 만들지 않도록 시작 전에 설정합니다.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

MODEL_PATH = "model.joblib"


def predict_score(model, study_hours):
    """공부 시간으로 시험 점수를 예측합니다."""
    data = pd.DataFrame({"study_hours": [study_hours]})
    score = float(model.predict(data)[0])
    return max(0, min(100, round(score, 2)))


def get_study_hours(prompt):
    """터미널에서 공부 시간을 입력받습니다."""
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
    print("프로그램 시작", flush=True)

    try:
        model = joblib.load(MODEL_PATH)
    except FileNotFoundError:
        print("model.joblib이 없습니다. 먼저 python train.py를 실행해 주세요.")
        return

    while True:
        print("\n1. 공부 시간으로 점수 예측")
        print("2. 두 학생의 점수 비교")
        print("3. 공부 시간을 늘렸을 때 점수 변화 확인")
        print("4. 종료")

        choice = input("기능 선택: ").strip()

        if choice == "1":
            hours = get_study_hours("공부 시간(시간): ")
            print("예상 시험 점수:", predict_score(model, hours))

        elif choice == "2":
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

        elif choice == "3":
            current_hours = get_study_hours("현재 공부 시간(시간): ")
            changed_hours = get_study_hours("늘린 공부 시간(시간): ")
            before = predict_score(model, current_hours)
            after = predict_score(model, changed_hours)
            print("변경 전 예상 점수:", before)
            print("변경 후 예상 점수:", after)
            print("예상 점수 변화:", round(after - before, 2))

        elif choice == "4":
            print("프로그램을 종료합니다.")
            break

        else:
            print("1~4 중에서 선택해 주세요.")


if __name__ == "__main__":
    main()
