# 🧠 SOTA Sentiment Analysis (DeBERTa-v3)

Dự án Phân tích Cảm xúc (Sentiment Analysis) sử dụng mô hình Transformer SOTA **DeBERTa-v3-small** trên bộ dữ liệu IMDB Movie Reviews (50,000 mẫu), đạt độ chính xác ~**94-96%**.

---

## 📁 Cấu trúc Dự án

```text
D:\Sentiment Analysis/
│
├── IMDB Dataset.csv            # Dữ liệu gốc Kaggle
├── requirements.txt            # Danh sách thư viện cần thiết
├── main.py                     # File chạy chính để Huấn luyện & Đánh giá
├── app.py                      # Giao diện Web tương tác (Streamlit)
│
├── src/                        # Các module cốt lõi
│   ├── config.py               # Quản lý tham số & đường dẫn
│   ├── dataset.py              # Xử lý dữ liệu & Tokenization
│   ├── train.py                # Pipeline huấn luyện SOTA DeBERTa
│   ├── predict.py              # Hàm suy luận (Inference)
│   └── explain.py              # Giải thích mô hình với SHAP
│
└── best_sentiment_model/       # Thư mục lưu mô hình sau khi train (Auto tạo)
```

---

## 🚀 Hướng Dẫn Sử Dụng

### 1. Kích hoạt môi trường và cài đặt thư viện
```bash
# Kích hoạt venv (nếu có)
.venv\Scripts\activate

# Cài đặt thư viện
pip install -r requirements.txt
```

### 2. Huấn luyện Mô hình
Chạy lệnh sau để bắt đầu quá trình fine-tuning mô hình DeBERTa-v3:
```bash
python main.py
```
*Mô hình tốt nhất sẽ tự động được lưu vào thư mục `best_sentiment_model/`.*

### 3. Thử nghiệm Dự đoán nhanh
```bash
python -m src.predict
```

### 4. Khởi chạy Giao diện Web (Streamlit App)
```bash
streamlit run app.py
```
*Giao diện hỗ trợ phân tích trực tiếp một câu hoặc tải file CSV lên để phân tích hàng loạt.*
