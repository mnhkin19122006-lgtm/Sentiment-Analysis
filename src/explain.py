import os
import shap
from . import config
from .predict import get_classifier

def explain_text(texts, output_html="shap_explanation.html"):
    """
    Giải thích quyết định phân tích cảm xúc của mô hình bằng SHAP.
    Xuất kết quả ra file HTML trực quan.
    """
    print("🔍 Đang khởi tạo SHAP Explainer...")
    classifier = get_classifier()
    explainer = shap.Explainer(classifier)
    
    if isinstance(texts, str):
        texts = [texts]
        
    print(f"⏳ Đang tính toán giá trị SHAP cho {len(texts)} mẫu văn bản...")
    shap_values = explainer(texts)
    
    # Lưu ra file HTML để mở xem trực quan trên trình duyệt
    html_content = shap.plots.text(shap_values[:, :, "POSITIVE"], display=False)
    with open(output_html, "w", encoding="utf-8") as f:
        f.write(f"<html><head><meta charset='utf-8'></head><body>{html_content}</body></html>")
        
    print(f"✅ Đã xuất báo cáo giải thích trực quan ra file: {os.path.abspath(output_html)}")
    return shap_values

if __name__ == "__main__":
    sample = "The visuals were breathtaking, but the story was horribly boring and slow."
    explain_text(sample)
