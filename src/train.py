import torch
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback
)

from . import config
from .dataset import load_and_split_data, prepare_tokenized_datasets

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    
    acc = accuracy_score(labels, predictions)
    f1 = f1_score(labels, predictions, average="weighted")
    
    return {
        "accuracy": acc,
        "f1": f1
    }

def train():
    print(f"🔥 Thiết bị huấn luyện: {config.DEVICE.upper()}")
    if torch.cuda.is_available():
        print(f"⚡ GPU: {torch.cuda.get_device_name(0)}")
        print(f"⚡ VRAM khả dụng: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")
    
    # 1. Tải và xử lý dữ liệu
    train_df, val_df, test_df = load_and_split_data()
    train_dataset, val_dataset, test_dataset, tokenizer, data_collator = prepare_tokenized_datasets(
        train_df, val_df, test_df
    )
    
    # 2. Khởi tạo mô hình Pretrained SOTA
    print(f"🤖 Đang khởi tạo mô hình: {config.MODEL_NAME}")
    model = AutoModelForSequenceClassification.from_pretrained(
        config.MODEL_NAME,
        num_labels=2,
        id2label=config.ID2LABEL,
        label2id=config.LABEL2ID
    )
    
    # 3. Cấu hình Training Arguments tối ưu cho CPU / GPU
    args_dict = {
        "output_dir": config.OUTPUT_DIR,
        "learning_rate": config.LEARNING_RATE,
        "per_device_train_batch_size": config.BATCH_SIZE,
        "per_device_eval_batch_size": config.BATCH_SIZE,
        "num_train_epochs": config.NUM_EPOCHS,
        "weight_decay": config.WEIGHT_DECAY,
        "save_strategy": "epoch",
        "load_best_model_at_end": True,
        "metric_for_best_model": "f1",
        "greater_is_better": True,
        "fp16": torch.cuda.is_available(),
        "dataloader_pin_memory": torch.cuda.is_available(),
        "warmup_steps": config.WARMUP_STEPS,
        "logging_steps": config.LOGGING_STEPS,
        "save_total_limit": 2,
        "report_to": "none"
    }
    
    # Tương thích giữa các phiên bản transformers mới và cũ
    try:
        training_args = TrainingArguments(eval_strategy="epoch", **args_dict)
    except TypeError:
        training_args = TrainingArguments(evaluation_strategy="epoch", **args_dict)
    
    # 4. Khởi tạo Trainer (Hỗ trợ cả transformers 4.x và 5.x)
    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset,
        "eval_dataset": val_dataset,
        "data_collator": data_collator,
        "compute_metrics": compute_metrics,
        "callbacks": [EarlyStoppingCallback(early_stopping_patience=config.EARLY_STOPPING_PATIENCE)]
    }
    try:
        trainer = Trainer(processing_class=tokenizer, **trainer_kwargs)
    except TypeError:
        trainer = Trainer(tokenizer=tokenizer, **trainer_kwargs)
    
    # 5. Huấn luyện
    print("\n" + "="*50)
    print(f"🚀 BẮT ĐẦU FINE-TUNING {config.MODEL_NAME.upper()}")
    print("="*50 + "\n")
    trainer.train()
    
    # 6. Đánh giá trên Validation & Test
    print("\n🔍 Đang đánh giá trên tập Validation...")
    val_results = trainer.evaluate(eval_dataset=val_dataset)
    print(f"📊 Kết quả Validation: Accuracy = {val_results.get('eval_accuracy', 0)*100:.2f}%, F1 = {val_results.get('eval_f1', 0):.4f}")
    
    print("\n🔍 Đang đánh giá trên tập Test độc lập...")
    test_results = trainer.evaluate(eval_dataset=test_dataset)
    print(f"🏆 KẾT QUẢ TEST CUỐI CÙNG: Accuracy = {test_results.get('eval_accuracy', 0)*100:.2f}%, F1 = {test_results.get('eval_f1', 0):.4f}")
    
    # 7. Lưu mô hình & tokenizer tốt nhất
    print(f"\n💾 Đang lưu mô hình tốt nhất vào: {config.MODEL_SAVE_PATH}")
    trainer.save_model(config.MODEL_SAVE_PATH)
    tokenizer.save_pretrained(config.MODEL_SAVE_PATH)
    print("✅ Lưu mô hình thành công! Sẵn sàng cho Production/Streamlit App.")

if __name__ == "__main__":
    train()
