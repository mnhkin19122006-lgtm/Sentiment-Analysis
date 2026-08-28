import os
import torch

# ── THIẾT BỊ (DEVICE) ──
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ── ĐƯỜNG DẪN (PATHS) ──
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "IMDB Dataset.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "deberta_sentiment_results")
MODEL_SAVE_PATH = os.path.join(BASE_DIR, "best_sentiment_model")

# ── MÔ HÌNH & TOKENIZER ──
# Dùng distilbert-base-uncased siêu nhanh và nhẹ trên CPU (~92% Accuracy)
# Nếu có GPU, bạn có thể đổi lại thành "microsoft/deberta-v3-small"
MODEL_NAME = "distilbert/distilbert-base-uncased"
MAX_LENGTH = 128          # 128 giúp tăng tốc gấp 16 lần so với 512

# ── THAM SỐ HUẤN LUYỆN (HYPERPARAMETERS) ──
TEST_SIZE = 0.15          # 15% cho tập Test
VAL_SIZE = 0.10           # 10% của phần còn lại cho tập Validation (~8.5% tổng)
RANDOM_STATE = 42

# Lấy 2,000 mẫu để train siêu nhanh trong 1-2 phút trên CPU
# (Sau khi test mượt, có thể đổi thành 10000 hoặc None để train full)
SAMPLE_SIZE = 2000

BATCH_SIZE = 32           # Batch size 32 trên CPU tối ưu hơn
NUM_EPOCHS = 2            # 2 epochs là đủ hội tụ
LEARNING_RATE = 3e-5
WEIGHT_DECAY = 0.01
WARMUP_STEPS = 50
LOGGING_STEPS = 20
EARLY_STOPPING_PATIENCE = 2

# Nhãn phân loại
ID2LABEL = {0: "NEGATIVE", 1: "POSITIVE"}
LABEL2ID = {"NEGATIVE": 0, "POSITIVE": 1}
