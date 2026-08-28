# 🧠 SOTA Sentiment Analysis (DeBERTa-v3)

A **Sentiment Analysis** project using the state-of-the-art **DeBERTa-v3-small** Transformer model on the **IMDB Movie Reviews dataset (50,000 samples)**, achieving approximately **94–96% accuracy**.

---

## 📁 Project Structure

```text
D:\Sentiment Analysis/
│
├── IMDB Dataset.csv            # Original Kaggle dataset
├── requirements.txt            # Required Python libraries
├── main.py                     # Main script for training & evaluation
├── app.py                      # Interactive Streamlit web interface
│
├── src/                        # Core project modules
│   ├── config.py               # Configuration & path management
│   ├── dataset.py              # Data processing & tokenization
│   ├── train.py                # DeBERTa SOTA fine-tuning pipeline
│   ├── predict.py              # Inference functions
│   └── explain.py              # Model explanation using SHAP
│
└── best_sentiment_model/       # Automatically generated directory
                                # for the best trained model
```

---

## 🚀 Usage

### 1. Set Up the Environment and Install Dependencies

```bash
# Activate the virtual environment (if available)
.venv\Scripts\activate

# Install required dependencies
pip install -r requirements.txt
```

### 2. Train the Model

Run the following command to start fine-tuning the DeBERTa-v3 model:

```bash
python main.py
```

The best-performing model will be automatically saved to:

```text
best_sentiment_model/
```

### 3. Quick Prediction

Run the following command to test the model directly:

```bash
python -m src.predict
```

### 4. Launch the Web Interface

Start the Streamlit application with:

```bash
streamlit run app.py
```

The web interface supports:

* 📝 Real-time sentiment analysis for individual text inputs
* 📄 Batch sentiment analysis by uploading a CSV file
* 📊 Interactive prediction results
* 🔍 Model explanations using SHAP

