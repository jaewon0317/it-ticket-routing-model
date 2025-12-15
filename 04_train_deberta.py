import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from transformers import get_linear_schedule_with_warmup, logging as transformers_logging
import torch
from torch.utils.data import TensorDataset, DataLoader, RandomSampler, SequentialSampler
from tqdm import tqdm
import logging
import time
import os
import pickle

# 0. 디바이스 및 로거 설정
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 로그 파일 이름 변경 (Accuracy 기준임)
log_filename = "training_log_best_acc.txt"
if os.path.exists(log_filename):
    os.remove(log_filename)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(message)s',
    handlers=[logging.FileHandler(log_filename, encoding='utf-8'), logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

transformers_logging.set_verbosity_error()

# 1. 데이터 로드
train_data_path = "data/data_final.csv"
full_dataset = pd.read_csv(train_data_path).dropna(subset=['Title', 'Issue', 'Category'])

# === [설정] 데이터 4,000개 사용 ===
TARGET_DATA_SIZE = 8000 

if len(full_dataset) > TARGET_DATA_SIZE:
    # 카테고리 비율 유지하며 샘플링
    dataset, _ = train_test_split(
        full_dataset, 
        train_size=TARGET_DATA_SIZE, 
        stratify=full_dataset['Category'], 
        random_state=2025
    )
    logger.info(f"전체 데이터 중 {TARGET_DATA_SIZE}개 추출 (Stratified)")
else:
    dataset = full_dataset
    logger.info(f"전체 데이터 사용 ({len(dataset)}개)")

text = (dataset['Title'] + " " + dataset['Issue']).tolist()

# 라벨 인코딩
label_encoder = LabelEncoder()
label = label_encoder.fit_transform(dataset['Category'].values)
num_labels = len(label_encoder.classes_)

# 2. 토큰화 (속도/메모리 최적화: max_length 128)
model_name = 'microsoft/deberta-v3-base'
tokenizer = AutoTokenizer.from_pretrained(model_name)
inputs = tokenizer(text, truncation=True, max_length=128, add_special_tokens=True, padding="max_length")

input_ids = inputs['input_ids']
attention_mask = inputs['attention_mask']

# 학습/검증 분리 (비율 유지)
train_inputs, val_inputs, train_labels, val_labels = train_test_split(
    input_ids, label, test_size=0.2, stratify=label, random_state=2025
)
train_masks, val_masks, _, _ = train_test_split(
    attention_mask, label, test_size=0.2, stratify=label, random_state=2025
)

# 3. DataLoader
batch_size = 16 
train_data = TensorDataset(torch.tensor(train_inputs), torch.tensor(train_masks), torch.tensor(train_labels))
train_dataloader = DataLoader(train_data, sampler=RandomSampler(train_data), batch_size=batch_size)

val_data = TensorDataset(torch.tensor(val_inputs), torch.tensor(val_masks), torch.tensor(val_labels))
val_dataloader = DataLoader(val_data, sampler=SequentialSampler(val_data), batch_size=batch_size)

# 4. 모델 설정
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)
model.to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-05, eps=1e-06)

# === [설정] Epoch 5회 (과적합 방지 최적 구간) ===
epochs = 6 
scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=len(train_dataloader)*epochs)

# === [핵심 변경] Loss 대신 Accuracy 기준 저장 ===
best_val_acc = 0  # 0부터 시작해서 더 높은 정확도가 나오면 저장

logger.info(f"\n===== 학습 시작 (Epochs: {epochs}, Save Policy: Best Accuracy) =====")

for e in range(epochs):
    start_time = time.time()
    
    # --- Training ---
    model.train()
    total_train_loss = 0
    for batch in tqdm(train_dataloader, desc=f"Epoch {e+1} Train", leave=False):
        b_ids, b_mask, b_label = tuple(t.to(device) for t in batch)
        model.zero_grad()
        outputs = model(b_ids, attention_mask=b_mask, labels=b_label)
        loss = outputs.loss
        total_train_loss += loss.item()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

    avg_train_loss = total_train_loss / len(train_dataloader)

    # --- Validation ---
    model.eval()
    total_val_loss = 0
    val_preds, val_true = [], []
    
    for batch in tqdm(val_dataloader, desc=f"Epoch {e+1} Val", leave=False):
        b_ids, b_mask, b_label = tuple(t.to(device) for t in batch)
        with torch.no_grad():
            outputs = model(b_ids, attention_mask=b_mask, labels=b_label)
        
        loss = outputs.loss
        total_val_loss += loss.item()
        
        logits = outputs.logits
        preds = torch.argmax(logits, dim=1)
        val_preds.extend(preds.cpu().numpy())
        val_true.extend(b_label.cpu().numpy())

    avg_val_loss = total_val_loss / len(val_dataloader)
    val_accuracy = accuracy_score(val_true, val_preds)
    elapsed = time.time() - start_time

    # 로그 출력
    logger.info(f"[Epoch {e+1}] Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Acc: {val_accuracy:.4f} | Time: {elapsed:.1f}s")

    # === [핵심 로직] 정확도(Accuracy)가 갱신되면 저장 ===
    if val_accuracy > best_val_acc:
        best_val_acc = val_accuracy
        
        save_path = "output/best_model"
        if not os.path.exists(save_path): os.makedirs(save_path)
        
        model.save_pretrained(save_path)
        tokenizer.save_pretrained(save_path)
        with open(f"{save_path}/label_encoder.pkl", "wb") as f:
            pickle.dump(label_encoder, f)
            
        logger.info(f"  -> ⭐ Best Model 갱신 및 저장 (Acc: {best_val_acc:.4f})")
    else:
        logger.info(f"  -> 성능 갱신 안됨 (Best Acc: {best_val_acc:.4f})")

logger.info("===== 전체 프로세스 종료 =====")