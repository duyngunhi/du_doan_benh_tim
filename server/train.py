# Thư viện
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import SGDClassifier
from scipy.stats import zscore
from sklearn.metrics import confusion_matrix, f1_score

# Danh sách tên cột dựa trên mô tả UCI
columns = [
    "age",       # Tuổi
    "sex",       # Giới tính (1=nam, 0=nữ)
    "cp",        # Loại đau ngực
    "trestbps",  # Huyết áp khi nghỉ
    "chol",      # Cholesterol
    "fbs",       # Đường huyết khi đói > 120mg/dl
    "restecg",   # Kết quả điện tâm đồ khi nghỉ
    "thalach",   # Nhịp tim tối đa
    "exang",     # Đau thắt ngực khi gắng sức
    "oldpeak",   # Chênh ST
    "slope",     # Độ dốc ST khi gắng sức
    "ca",        # Số mạch máu lớn
    "thal",      # Kết quả test thalassemia
    "target"     # Mức độ bệnh tim
]

# Đọc dữ liệu
df = pd.read_csv('processed.cleveland.data', names=columns)

# 1. Thay các giá trị đặc biệt thành NaN
df.replace(['?'], pd.NA, inplace=True)

# 2. Thống kê số lượng và % giá trị missing ở mỗi cột
missing_count = df.isnull().sum()
missing_percent = (missing_count / len(df)) * 100
print("=== Thống kê giá trị missing ===")
print(pd.DataFrame({
    'missing_count': missing_count,
    'missing_percent': missing_percent
}))

# 3. Đếm số dòng có ít nhất 1 giá trị missing
rows_with_missing = df.isnull().any(axis=1).sum()
print(f"\nSố dòng có giá trị missing: {rows_with_missing}")

# 4. Xóa các dòng có giá trị missing
df_clean = df.dropna()

print(f"Số dòng sau khi xóa: {len(df_clean)} (ban đầu {len(df)})")
df=df_clean
df["target"] = df["target"].apply(lambda x: 1 if int(x) >= 1 else 0)
df["age"] = df["age"].astype(int)
df["sex"] = df["sex"].astype(int)
df["cp"] = df["cp"].astype(int)
df["trestbps"] = df["trestbps"].astype(int)
df["chol"] = df["chol"].astype(int)
df["fbs"] = df["fbs"].astype(int)
df["restecg"] = df["restecg"].astype(int)
df["thalach"] = df["thalach"].astype(int)
df["exang"] = df["exang"].astype(int)
df["slope"] = df["slope"].astype(int)
df["ca"] = df["ca"].astype(float).astype(int)
df["thal"] = df["thal"].astype(float).astype(int)

# Tạo boxplot cho từng cột
plt.figure(figsize=(15,8))
sns.boxplot(data=df)
plt.xticks(rotation=45)
plt.title("Biểu đồ boxplot kiểm tra outlier")
plt.show()

# Tính z-score cho toàn bộ các cột số
numeric_cols = df.select_dtypes(include=[np.number]).columns
z_scores = np.abs(zscore(df[numeric_cols]))

# Xác định hàng nào có bất kỳ giá trị nào vượt ngưỡng
threshold = 2.5
outlier_rows = (z_scores > threshold).any(axis=1)

print(f"Số dòng outlier: {outlier_rows.sum()}")

# Lọc bỏ các dòng outlier
df_no_outlier = df[~outlier_rows]

print(f"Số dòng sau khi loại outlier: {len(df_no_outlier)} (ban đầu {len(df)})")
# Đếm số lượng mẫu mỗi lớp
print(df['target'].value_counts(normalize=True) * 100)

def thong_ke_du_lieu(df):
    print("===== Thông tin chung =====")
    print(df.info())
    print("\n===== 5 dòng đầu =====")
    print(df.head())
    print("\n===== Thống kê mô tả =====")
    print(df.describe(include='all').round(1))
    print("\n===== Số giá trị null =====")
    print(df.isnull().sum())
    print("\n===== Kiểu dữ liệu =====")
    print(df.dtypes)
    print("\n===== Thống kê giá trị theo từng cột =====")
    for col in df.columns:
        print(f"\n--- {col} ---")
        print(df[col].value_counts())

thong_ke_du_lieu(df)

# Vẽ lại boxplot sau khi loại outlier
plt.figure(figsize=(15,8))
sns.boxplot(data=df_no_outlier)
plt.xticks(rotation=45)
plt.title("Boxplot sau khi loại outlier bằng Z-score")
plt.show()

df=df_no_outlier
print(df.info())
corr = df.corr(method='pearson')
plt.figure(figsize=(10,8))
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.show()

df=df.drop(columns=["fbs"])
# Lấy ngẫu nhiên 56 dòng làm test, random_state để cố định kết quả
# Lấy mẫu stratified
test_0 = df[df['target']==0].sample(n=28, random_state=42)
test_1 = df[df['target']==1].sample(n=28, random_state=42)

# Ghép lại
test_df = pd.concat([test_0, test_1]).sample(frac=1, random_state=42)  
train_df = df.drop(test_df.index)

# Phần còn lại là train
train_df = df.drop(test_df.index)
df=train_df

# =========================
# 2) CHUẨN BỊ DỮ LIỆU (GIẢ ĐỊNH df ĐÃ SẠCH + target = 0/1)
# =========================

# tách đặc trưng và nhãn
target_col = 'target'
X = df.drop(columns=[target_col]).copy()
y = df[target_col].astype(int).copy()

# Chọn cột liên tục để scale (giữ đúng với bộ Cleveland)
continuous_cols = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
categorical_cols = ['cp', 'restecg','slope','thal','ca']
# Các cột còn lại coi là phân loại/nhị phân -> không scale
other_cols = [c for c in X.columns if c not in continuous_cols]

# Bộ biến đổi cột: scale các cột liên tục về [0,1], giữ nguyên phần còn lại
preprocess = ColumnTransformer(
    transformers=[
        ('scale', MinMaxScaler(), continuous_cols),
        ('ohe', OneHotEncoder(sparse_output=False, handle_unknown='ignore'), categorical_cols),
        ('pass', 'passthrough', other_cols),
    ],
    remainder='drop'  # bỏ đi cột không được chỉ định (nếu có)
)

# =========================
# 3) XÂY DỰNG PIPELINE CHO TỪNG MÔ HÌNH
# =========================

models = {
    "DecisionTree": Pipeline(steps=[
        ('prep', preprocess),
        ('model', DecisionTreeClassifier(
            random_state=42
        ))
    ]),
    "NaiveBayes": Pipeline(steps=[
        ('prep', preprocess),
        ('model', GaussianNB())  # Gaussian cho đặc trưng liên tục
    ]),
    "SVM": Pipeline(steps=[
        ('prep', preprocess),
        ('model', SGDClassifier(
            loss='hinge',          # 'hinge' tương đương Linear SVM
            class_weight='balanced',
            random_state=42,
            max_iter=1000,
            tol=0.001
        ))
    ]),
}

# =========================
# 4) CROSS-VALIDATION (CÓ TRAIN & TEST)
# =========================

cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
print("\n===== 10-Fold CV (Train & Test Accuracy) =====")
scoring = {
    'f1': 'f1',
    'roc_auc': 'roc_auc'
}
for name, pipe in models.items():
    scores = cross_validate(
        pipe,
        X, y,
        cv=cv,
        scoring=scoring,
        return_train_score=True
    )
    from sklearn.model_selection import cross_val_predict
    y_pred_cv = cross_val_predict(pipe, X, y, cv=cv)
    cm = confusion_matrix(y, y_pred_cv)
    print(f"\n{name}:")
    print(cm)
    print(f"{name}:")
    print(f"Train F1: {scores['train_f1'].mean():.4f} ± {scores['train_f1'].std():.4f}")
    print(f"Test F1 : {scores['test_f1'].mean():.4f} ± {scores['test_f1'].std():.4f}")
    print(f"Train AUC: {scores['train_roc_auc'].mean():.4f} ± {scores['train_roc_auc'].std():.4f}")
    print(f"Test AUC : {scores['test_roc_auc'].mean():.4f} ± {scores['test_roc_auc'].std():.4f}")

# =========================
# 5) HUẤN LUYỆN LẠI MÔ HÌNH
# =========================

# 1) Huấn luyện lại SVM trên tập train
svm_pipeline = models['SVM']
svm_pipeline.fit(X, y)

# 2) Lưu pipeline SVM ra file
joblib.dump(svm_pipeline, 'model.pkl')
print("\nĐã lưu pipeline SVM ra file 'model.pkl'")

# 3) Lưu file test (nếu muốn giữ lại)
test_df.to_csv("test.csv", index=False)
# =========================
# 6) Đánh giá SVM trên test_df
# =========================

X_test = test_df.drop(columns=['target'])
y_test = test_df['target'].astype(int)

# Transform dữ liệu test với pipeline
X_test_trans = svm_pipeline.named_steps['prep'].transform(X_test)
clf = svm_pipeline.named_steps['model']

# Dự đoán trên test
y_pred = clf.predict(X_test_trans)

f1 = f1_score(y_test, y_pred)

print("\n===== Đánh giá SVM trên tập test =====")
print(f"F1 score : {f1:.4f}")

# Lưu kết quả metrics vào file
with open("f1.txt", "w", encoding="utf-8") as f:
    f.write(f"{f1:.4f}")
