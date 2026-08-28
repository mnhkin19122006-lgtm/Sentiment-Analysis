import pandas as pd
from sklearn.model_selection import train_test_split
from datasets import Dataset
from transformers import AutoTokenizer, DataCollatorWithPadding

from . import config

def load_and_split_data(data_path=config.DATA_PATH):
    """
    Đọc dữ liệu từ file CSV, mã hóa nhãn và chia tập Train / Val / Test chuẩn Stratified.
    """
    print(f"📖 Đang đọc dữ liệu từ: {data_path}")
    df = pd.read_csv(data_path)
    
    # Map nhãn dạng text thành số
    df["label"] = df["sentiment"].map({"positive": 1, "negative": 0})
    
    # Nếu cấu hình lấy mẫu thử nghiệm nhanh
    if config.SAMPLE_SIZE is not None and config.SAMPLE_SIZE < len(df):
        print(f"⚡ Đang lấy mẫu thử nghiệm nhanh: {config.SAMPLE_SIZE:,} dòng")
        df = df.sample(n=config.SAMPLE_SIZE, random_state=config.RANDOM_STATE)
    
    # Tách tập Test (15%)
    train_val_df, test_df = train_test_split(
        df,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=df["label"]
    )
    
    # Tách tập Validation từ phần còn lại (10%)
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=config.VAL_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=train_val_df["label"]
    )
    
    print(f"📊 Kích thước dữ liệu:")
    print(f"   - Tập Huấn luyện (Train): {len(train_df):,} mẫu")
    print(f"   - Tập Kiểm định (Val):    {len(val_df):,} mẫu")
    print(f"   - Tập Kiểm thử (Test):   {len(test_df):,} mẫu")
    
    return train_df, val_df, test_df

def prepare_tokenized_datasets(train_df, val_df, test_df, model_name=config.MODEL_NAME, max_length=config.MAX_LENGTH):
    """
    Chuyển đổi DataFrame sang HuggingFace Dataset và áp dụng Tokenizer.
    """
    print(f"⚙️ Đang tải Tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Chuyển sang Dataset
    train_dataset = Dataset.from_pandas(train_df[["review", "label"]], preserve_index=False)
    val_dataset = Dataset.from_pandas(val_df[["review", "label"]], preserve_index=False)
    test_dataset = Dataset.from_pandas(test_df[["review", "label"]], preserve_index=False)
    
    def tokenize_fn(batch):
        return tokenizer(
            batch["review"],
            truncation=True,
            max_length=max_length
        )
    
    print("⏳ Đang tokenize dữ liệu...")
    train_dataset = train_dataset.map(tokenize_fn, batched=True, remove_columns=["review"])
    val_dataset = val_dataset.map(tokenize_fn, batched=True, remove_columns=["review"])
    test_dataset = test_dataset.map(tokenize_fn, batched=True, remove_columns=["review"])
    
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    
    return train_dataset, val_dataset, test_dataset, tokenizer, data_collator
