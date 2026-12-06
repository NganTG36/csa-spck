from pathlib import Path          # dùng để tìm đường dẫn file
import streamlit as st                # thư viện làm trang web
import pandas as pd                   # đọc và xử lý bảng dữ liệu
from sklearn.linear_model import LinearRegression   # mô hình hồi quy tuyến tính

st.title("Dự đoán Calories khi tập luyện")           # tiêu đề trang

# Đọc file calories.csv nằm CÙNG THƯ MỤC với app.py (chạy ở đâu cũng tìm được)
df = pd.read_csv(Path(__file__).parent / "calories.csv")
# Đổi tên cột sang tiếng Việt (từ đây trở đi dùng tên mới)
df = df.rename(columns={
    "User_ID": "Mã người dùng",
    "Gender": "Giới tính",
    "Age": "Tuổi",
    "Height": "Chiều cao",
    "Weight": "Cân nặng",
    "Duration": "Thời gian tập",
    "Heart_Rate": "Nhịp tim",
    "Body_Temp": "Nhiệt độ cơ thể",
})

# ---------- Biểu đồ 1: Thời gian tập và Calories ----------
st.subheader("1. Tập càng lâu, đốt càng nhiều calories")
st.scatter_chart(df, x="Thời gian tập", y="Calories")     # biểu đồ chấm: mỗi chấm là 1 lượt tập
st.write("Mỗi chấm là một lượt tập. Các chấm đi lên theo một đường thẳng.")

# ---------- Biểu đồ 2: Nhịp tim và Calories ----------
st.subheader("2. Nhịp tim càng cao, đốt càng nhiều calories")
st.scatter_chart(df, x="Nhịp tim", y="Calories")   # biểu đồ chấm: nhịp tim và calories
st.write("Chấm đi lên từ trái sang phải: nhịp tim cao hơn thì đốt nhiều calories hơn.")

# ---------- Biểu đồ 3: Calories theo nhóm tuổi ----------
st.subheader("3. Calories trung bình theo nhóm tuổi")
# Chia tuổi thành từng nhóm
df["Nhóm tuổi"] = pd.cut(df["Tuổi"], bins=[19, 29, 39, 49, 59, 69, 79],
                         labels=["20-29", "30-39", "40-49", "50-59", "60-69", "70-79"])
theo_tuoi = df.groupby("Nhóm tuổi", observed=True)["Calories"].mean()   # calories trung bình mỗi nhóm
st.bar_chart(theo_tuoi)                              # biểu đồ cột
st.write("Nhóm tuổi càng lớn thì calories trung bình càng cao.")

# ---------- Biểu đồ 4: Mức độ liên quan với Calories ----------
st.subheader("4. Biến nào liên quan nhiều nhất đến Calories?")
cac_bien = ["Tuổi", "Chiều cao", "Cân nặng", "Thời gian tập", "Nhịp tim", "Nhiệt độ cơ thể"]
tuong_quan = df[cac_bien + ["Calories"]].corr()["Calories"].drop("Calories")   # tính mức độ liên quan
st.bar_chart(tuong_quan)                             # biểu đồ cột
st.write("Cột càng cao thì càng liên quan. Thời gian tập cao nhất, Chiều cao và Cân nặng gần như bằng 0.")

# ---------- Mô hình hồi quy tuyến tính ----------
X = df[["Thời gian tập", "Nhịp tim", "Tuổi"]]            # các biến dùng để dự đoán
y = df["Calories"]                                   # thứ cần dự đoán
mo_hinh = LinearRegression()                         # tạo mô hình
mo_hinh.fit(X, y)                                    # cho mô hình học từ dữ liệu

# ---------- Dự đoán ----------
st.subheader("5. Thử dự đoán")
duration = st.slider("Thời gian tập (phút)", 1, 30, 20)   # thanh trượt: nhỏ nhất, lớn nhất, mặc định
heart_rate = st.slider("Nhịp tim (bpm)", 67, 128, 100)
age = st.slider("Tuổi", 20, 79, 25)

nguoi_moi = pd.DataFrame({"Thời gian tập": [duration], "Nhịp tim": [heart_rate], "Tuổi": [age]})
ket_qua = mo_hinh.predict(nguoi_moi)[0]              # dự đoán calories cho người này
st.metric("Calories dự đoán (kcal)", round(ket_qua))  # hiện kết quả
