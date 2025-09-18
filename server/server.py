from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
import json
from copy import deepcopy
import os
from sklearn.metrics import f1_score
import numpy as np

# Load mô hình đã train
model = joblib.load("model.pkl")

app = FastAPI()

# Input schema
class HeartInput(BaseModel):
    age: int
    sex: int
    cp: int
    trestbps: int
    chol: int
    restecg: int
    thalach: int
    exang: int
    oldpeak: float
    slope: int
    ca: int
    thal: int

# API dự báo
@app.post("/predict")
def predict(data: HeartInput):
    X = pd.DataFrame([data.model_dump()])
    y_pred = model.predict(X)[0]
    return {"prediction": int(y_pred)}

# Hàm load feedback
def load_feedbacks():
    records = []
    try:
        with open("feedback.jsonl", "r") as f:
            for line in f:
                r = json.loads(line.strip())
                inp = r["input"]
                pred = r["prediction"]
                correct = r["correct"]
                # Nếu correct=True thì nhãn = prediction, ngược lại = 1 - prediction
                inp["target"] = pred if correct else 1 - pred
                records.append(inp)
    except FileNotFoundError:
        return pd.DataFrame(columns=["target"])
    return pd.DataFrame(records)


@app.post("/feedback")
def feedback(data: dict):
    global model  # thêm dòng này để retrain sửa model toàn cục

    # Lưu feedback vào file
    with open("feedback.jsonl", "a") as f:
        f.write(json.dumps(data) + "\n")

    # Đếm số feedback
    df_fb = load_feedbacks()
    if len(df_fb) % 5 == 0 and len(df_fb['target'].unique()) == 2:   # cứ mỗi 5 feedback thì retrain
        retrain()
    return {"status": "saved (retrain if needed)"}

@app.post("/retrain")
def retrain():
    global model  # cần để thay model toàn cục

    # 1. Load feedback
    df_fb = load_feedbacks()
    if df_fb.empty:
        return {"status": "No feedback to train"}

    df_fb.replace(["?"], pd.NA, inplace=True)
    df_fb.dropna(inplace=True)
    X_fb = df_fb.drop(columns=["target"])
    y_fb = df_fb["target"].astype(int)

    # 2. Transform dữ liệu feedback với pipeline gốc
    X_fb_trans = model.named_steps['prep'].transform(X_fb)

    # 3. Partial fit trên SVM
    clf = model.named_steps['model']
    clf.partial_fit(X_fb_trans, y_fb, classes=np.array([0,1]))

    # 4. Load F1 cũ từ file
    f1_file = "f1.txt"
    if os.path.exists(f1_file):
        with open(f1_file, "r", encoding="utf-8") as f:
            f1_old = float(f.read().strip())
    else:
        f1_old = 0.0  # nếu file chưa có, coi như 0

    # 5. Đánh giá F1 mới trên test set (cố định) để so sánh
    test_df = pd.read_csv("test.csv")
    X_test = test_df.drop(columns=["target"])
    y_test = test_df["target"].astype(int)
    X_test_trans = model.named_steps['prep'].transform(X_test)
    y_pred_new = clf.predict(X_test_trans)
    f1_new = f1_score(y_test, y_pred_new)

    # 6. Ghi F1 mới vào file
    with open("f1_report.txt", "w", encoding="utf-8") as f:
        f.write(f"Old Model F1: {f1_old:.4f}\n")
        f.write(f"New Model F1: {f1_new:.4f}\n")

    # 7. Lưu model mới nếu cải thiện
    if f1_new > f1_old:
        joblib.dump(model, "model.pkl")  # ghi đè model ban đầu
        with open(f1_file, "w", encoding="utf-8") as f:
            f.write(f"{f1_new:.4f}")
        if os.path.exists("feedback.jsonl"):
            os.remove("feedback.jsonl")
        return {"status": "retrain completed, model updated", "f1_old": f1_old, "f1_new": f1_new}
    else:
        return {"status": "retrain completed, no improvement", "f1_old": f1_old, "f1_new": f1_new}
