"""
===================================================================
🚀 PIPELINE PHÂN TÍCH CẢM XÚC TIẾNG ANH VỚI DeBERTa-v3 SOTA
Dữ liệu: IMDB Dataset (50,000 Movie Reviews)
===================================================================
"""
import os
import sys

# Đảm bảo đường dẫn gốc được nhận diện đúng
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.train import train
from src.predict import predict_sentiment

def main():
    print("="*60)
    print("🌟 BẮT ĐẦU QUY TRÌNH HUẤN LUYỆN & KIỂM ĐỊNH MÔ HÌNH")
    print("="*60)
    
    # 1. Huấn luyện và lưu mô hình
    train()
    
    # 2. Thử nghiệm dự đoán thực tế sau khi train xong
    print("\n" + "="*60)
    print("🧪 DỰ ĐOÁN THỬ NGHIỆM TRÊN CÁC CÂU REVIEW PHỨC TẠP")
    print("="*60)
    
    sample_texts = [
        "This movie was absolutely amazing. The acting was fantastic and I loved every minute of it.",
        "This movie was terrible. The story was boring and the acting was awful.",
        "The visuals were breathtaking, but the story was horribly boring and slow."
    ]
    
    for text in sample_texts:
        res = predict_sentiment(text)
        emoji = "😊" if res["label"] == "POSITIVE" else "😡"
        print(f"\n📝 Review: \"{text}\"")
        print(f"👉 Kết quả: {res['label']} {emoji} | Độ tin cậy: {res['score']*100:.2f}%")

if __name__ == "__main__":
    main()
