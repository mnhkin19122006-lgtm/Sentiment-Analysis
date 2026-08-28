import os
import torch
from transformers import pipeline

from . import config

_classifier = None

def get_classifier(model_path=config.MODEL_SAVE_PATH):
    """
    Singleton loader cho text-classification pipeline.
    """
    global _classifier
    if _classifier is None:
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"❌ Không tìm thấy model tại '{model_path}'. "
                "Vui lòng chạy `python main.py` hoặc `python -m src.train` để huấn luyện trước!"
            )
        
        device = 0 if torch.cuda.is_available() else -1
        _classifier = pipeline(
            "text-classification",
            model=model_path,
            tokenizer=model_path,
            device=device,
            top_k=None
        )
    return _classifier

def predict_sentiment(text: str, model_path=config.MODEL_SAVE_PATH):
    """
    Dự đoán cảm xúc của một đoạn văn bản.
    Trả về dict: { 'label': 'POSITIVE'/'NEGATIVE', 'score': float, 'details': dict }
    """
    classifier = get_classifier(model_path)
    results = classifier(text)[0]
    
    scores = {res["label"]: res["score"] for res in results}
    pos_score = scores.get("POSITIVE", 0.0)
    neg_score = scores.get("NEGATIVE", 0.0)
    
    top_label = "POSITIVE" if pos_score >= neg_score else "NEGATIVE"
    top_score = max(pos_score, neg_score)
    
    return {
        "text": text,
        "label": top_label,
        "score": top_score,
        "positive_score": pos_score,
        "negative_score": neg_score
    }

if __name__ == "__main__":
    test_sentences = [
        "This movie was absolutely amazing. The acting was fantastic and I loved every minute of it.",
        "This movie was terrible. The story was boring and the acting was awful.",
        "The visuals were breathtaking, but the story was horribly boring and slow."
    ]
    
    print("🧪 KIỂM THỬ DỰ ĐOÁN VĂN BẢN THỰC TẾ:")
    for text in test_sentences:
        res = predict_sentiment(text)
        emoji = "😊" if res["label"] == "POSITIVE" else "😡"
        print(f"\n📝 Review: \"{text}\"")
        print(f"👉 Dự đoán: {res['label']} {emoji} (Độ tin cậy: {res['score']*100:.2f}%)")
        print(f"   [Positive: {res['positive_score']*100:.2f}% | Negative: {res['negative_score']*100:.2f}%]")
