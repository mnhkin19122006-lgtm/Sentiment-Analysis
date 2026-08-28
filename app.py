import os
import streamlit as st
import torch
from transformers import pipeline
import plotly.graph_objects as go

st.set_page_config(
    page_title="SOTA Sentiment Analyzer",
    page_icon="🧠",
    layout="centered"
)

st.title("🧠 AI Sentiment Analysis Studio")
st.caption("Mô hình DeBERTa-v3 Transformer phân tích cảm xúc ngữ cảnh chuyên sâu (~95% Accuracy)")

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "best_sentiment_model")

# Kiểm tra xem mô hình đã được train chưa
if not os.path.exists(MODEL_PATH):
    st.error(
        f"⚠️ Chưa tìm thấy mô hình tại `{MODEL_PATH}`!\n\n"
        "👉 **Cách khắc phục:** Mở Terminal và chạy lệnh sau để huấn luyện mô hình:\n"
        "```bash\npython main.py\n```"
    )
    st.stop()

device = 0 if torch.cuda.is_available() else -1

if torch.cuda.is_available():
    st.success(f"⚡ Đang tăng tốc bằng GPU: **{torch.cuda.get_device_name(0)}**")
else:
    st.info("💻 Đang chạy trên CPU")

@st.cache_resource
def load_pipeline():
    return pipeline(
        "text-classification",
        model=MODEL_PATH,
        tokenizer=MODEL_PATH,
        device=device,
        top_k=None
    )

pipe = load_pipeline()

# Tabs giao diện
tab1, tab2 = st.tabs(["📝 Phân tích văn bản đơn", "📂 Phân tích hàng loạt (CSV)"])

with tab1:
    text_input = st.text_area(
        "Nhập đánh giá / văn bản tiếng Anh cần phân tích:",
        value="This movie exceeded all my expectations! Outstanding performance by the cast and stunning visuals.",
        height=130
    )

    col_btn, _ = st.columns([1, 2])
    with col_btn:
        analyze_btn = st.button("🚀 Phân tích ngay", use_container_width=True)

    if analyze_btn:
        if text_input.strip():
            with st.spinner("Đang phân tích ngữ cảnh với DeBERTa-v3..."):
                results = pipe(text_input)[0]

                scores = {result["label"]: result["score"] for result in results}
                pos_score = scores.get("POSITIVE", 0.0)
                neg_score = scores.get("NEGATIVE", 0.0)

                if pos_score >= neg_score:
                    top_label = "POSITIVE 😊"
                    top_score = pos_score
                    theme_color = "#00CC96"
                else:
                    top_label = "NEGATIVE 😡"
                    top_score = neg_score
                    theme_color = "#FF4B4B"

                st.divider()

                c1, c2 = st.columns([1, 2])

                with c1:
                    st.metric(label="Cảm xúc dự đoán", value=top_label)
                    st.metric(label="Độ tin cậy", value=f"{top_score * 100:.2f}%")

                with c2:
                    fig = go.Figure(
                        go.Bar(
                            x=[neg_score * 100, pos_score * 100],
                            y=["Negative", "Positive"],
                            orientation="h",
                            marker=dict(color=["#FF4B4B", "#00CC96"]),
                            text=[f"{neg_score*100:.1f}%", f"{pos_score*100:.1f}%"],
                            textposition="auto"
                        )
                    )
                    fig.update_layout(
                        title="Phân bố xác suất (%)",
                        xaxis_range=[0, 100],
                        height=200,
                        margin=dict(l=0, r=0, t=30, b=0)
                    )
                    st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("⚠️ Vui lòng nhập văn bản!")

with tab2:
    st.subheader("Tải lên file CSV")
    uploaded_file = st.file_uploader("Chọn file CSV chứa cột văn bản", type=["csv"])
    if uploaded_file is not None:
        import pandas as pd
        df_upload = pd.read_csv(uploaded_file)
        st.write("Dữ liệu xem trước:", df_upload.head(3))
        
        text_column = st.selectbox("Chọn cột chứa văn bản:", df_upload.columns)
        if st.button("🚀 Phân tích toàn bộ file"):
            with st.spinner("Đang xử lý toàn bộ tập dữ liệu..."):
                texts = df_upload[text_column].astype(str).tolist()
                preds = pipe(texts, batch_size=16)
                
                labels = []
                confidences = []
                for p in preds:
                    p_dict = {item['label']: item['score'] for item in p}
                    p_label = "POSITIVE" if p_dict.get("POSITIVE", 0) >= p_dict.get("NEGATIVE", 0) else "NEGATIVE"
                    labels.append(p_label)
                    confidences.append(max(p_dict.values()))
                
                df_upload["predicted_sentiment"] = labels
                df_upload["confidence"] = confidences
                
                st.success("✅ Phân tích hoàn tất!")
                st.dataframe(df_upload.head(10))
                
                csv_download = df_upload.to_csv(index=False).encode('utf-8')
                st.download_button(
                    "📥 Tải file kết quả (CSV)",
                    data=csv_download,
                    file_name="sentiment_predictions.csv",
                    mime="text/csv"
                )