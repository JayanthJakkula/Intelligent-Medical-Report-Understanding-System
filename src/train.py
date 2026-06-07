import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

# Import models
try:
    from src.models import BaselineModel, SelfAttentionModel
except ImportError:
    from models import BaselineModel, SelfAttentionModel

# Set up paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')

CLEANED_CSV_PATH = os.path.join(DATA_DIR, 'cleaned_data.csv')
VOCAB_JSON_PATH = os.path.join(DATA_DIR, 'vocab.json')
CLASS_MAPPING_PATH = os.path.join(DATA_DIR, 'class_mapping.json')

BASELINE_MODEL_PATH = os.path.join(DATA_DIR, 'baseline_model.pth')
ATTENTION_MODEL_PATH = os.path.join(DATA_DIR, 'attention_model.pth')

MAX_LEN = 256
BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 1e-3
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class MedicalDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_len=256):
        self.texts = texts.reset_index(drop=True)
        self.labels = labels.reset_index(drop=True)
        self.vocab = vocab
        self.max_len = max_len
        
    def __len__(self):
        return len(self.texts)
        
    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        
        words = text.split()
        
        # Map words to IDs
        ids = [self.vocab.get(w, self.vocab.get("<UNK>", 1)) for w in words]
        
        # Pad / Truncate
        if len(ids) < self.max_len:
            mask = [1] * len(ids) + [0] * (self.max_len - len(ids))
            ids = ids + [self.vocab.get("<PAD>", 0)] * (self.max_len - len(ids))
        else:
            ids = ids[:self.max_len]
            mask = [1] * self.max_len
            
        return {
            'ids': torch.tensor(ids, dtype=torch.long),
            'mask': torch.tensor(mask, dtype=torch.long),
            'label': torch.tensor(label, dtype=torch.long)
        }

def train_model(model, dataloader, criterion, optimizer, is_attention=False):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for batch in dataloader:
        ids = batch['ids'].to(DEVICE)
        mask = batch['mask'].to(DEVICE)
        labels = batch['label'].to(DEVICE)
        
        optimizer.zero_grad()
        
        if is_attention:
            outputs, _ = model(ids, mask)
        else:
            outputs = model(ids)
            
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
    return total_loss / len(dataloader), correct / total

def evaluate_model(model, dataloader, is_attention=False):
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in dataloader:
            ids = batch['ids'].to(DEVICE)
            mask = batch['mask'].to(DEVICE)
            labels = batch['label'].to(DEVICE)
            
            if is_attention:
                outputs, _ = model(ids, mask)
            else:
                outputs = model(ids)
                
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    return np.array(all_labels), np.array(all_preds)

def main():
    print(f"Using device: {DEVICE}")
    
    # 1. Load data & vocab
    df = pd.read_csv(CLEANED_CSV_PATH)
    with open(VOCAB_JSON_PATH, 'r', encoding='utf-8') as f:
        vocab_data = json.load(f)
    vocab = vocab_data['vocab']
    
    # Define target classes and mapping
    target_classes = ['Cardiology', 'Neurology', 'Orthopedics', 'Radiology', 'Dermatology']
    class_to_idx = {name: i for i, name in enumerate(target_classes)}
    idx_to_class = {i: name for i, name in enumerate(target_classes)}
    
    # Save class mapping
    with open(CLASS_MAPPING_PATH, 'w', encoding='utf-8') as f:
        json.dump({'class_to_idx': class_to_idx, 'idx_to_class': idx_to_class}, f, indent=4)
    print("Class mapping saved.")
    
    df['label'] = df['target_specialty'].map(class_to_idx)
    
    # 2. Split data (Stratified split due to class imbalance)
    X = df['clean_transcription']
    y = df['label']
    
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    
    print(f"Train size: {len(X_train)}, Validation size: {len(X_val)}")
    
    # Create datasets and dataloaders
    train_dataset = MedicalDataset(X_train, y_train, vocab, MAX_LEN)
    val_dataset = MedicalDataset(X_val, y_val, vocab, MAX_LEN)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    vocab_size = len(vocab)
    num_classes = len(target_classes)
    
    # --- 3. Train Baseline Model ---
    print("\n=== Training Baseline Model ===")
    baseline_model = BaselineModel(
        vocab_size=vocab_size, 
        embed_dim=128, 
        hidden_dim=64, 
        num_classes=num_classes
    ).to(DEVICE)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(baseline_model.parameters(), lr=LEARNING_RATE)
    
    best_val_acc = 0.0
    for epoch in range(1, EPOCHS + 1):
        loss, acc = train_model(baseline_model, train_loader, criterion, optimizer, is_attention=False)
        val_labels, val_preds = evaluate_model(baseline_model, val_loader, is_attention=False)
        val_acc = accuracy_score(val_labels, val_preds)
        
        print(f"Epoch {epoch:02d}/{EPOCHS} | Train Loss: {loss:.4f} | Train Acc: {acc*100:.2f}% | Val Acc: {val_acc*100:.2f}%")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(baseline_model.state_dict(), BASELINE_MODEL_PATH)
            
    print(f"Baseline training complete. Best Val Acc: {best_val_acc*100:.2f}%")
    
    # Evaluate best Baseline model
    baseline_model.load_state_dict(torch.load(BASELINE_MODEL_PATH))
    val_labels, val_preds = evaluate_model(baseline_model, val_loader, is_attention=False)
    print("\nBaseline Model Classification Report:")
    print(classification_report(val_labels, val_preds, target_names=target_classes, zero_division=0))
    
    # --- 4. Train Self-Attention Model ---
    print("\n=== Training Self-Attention Model ===")
    attention_model = SelfAttentionModel(
        vocab_size=vocab_size,
        embed_dim=128,
        num_heads=4,
        hidden_dim=64,
        num_classes=num_classes,
        max_len=MAX_LEN
    ).to(DEVICE)
    
    optimizer = optim.Adam(attention_model.parameters(), lr=LEARNING_RATE)
    
    best_attn_val_acc = 0.0
    for epoch in range(1, EPOCHS + 1):
        loss, acc = train_model(attention_model, train_loader, criterion, optimizer, is_attention=True)
        val_labels, val_preds = evaluate_model(attention_model, val_loader, is_attention=True)
        val_acc = accuracy_score(val_labels, val_preds)
        
        print(f"Epoch {epoch:02d}/{EPOCHS} | Train Loss: {loss:.4f} | Train Acc: {acc*100:.2f}% | Val Acc: {val_acc*100:.2f}%")
        
        if val_acc > best_attn_val_acc:
            best_attn_val_acc = val_acc
            torch.save(attention_model.state_dict(), ATTENTION_MODEL_PATH)
            
    print(f"Self-Attention training complete. Best Val Acc: {best_attn_val_acc*100:.2f}%")
    
    # Evaluate best Self-Attention model
    attention_model.load_state_dict(torch.load(ATTENTION_MODEL_PATH))
    val_labels, val_preds = evaluate_model(attention_model, val_loader, is_attention=True)
    print("\nSelf-Attention Model Classification Report:")
    print(classification_report(val_labels, val_preds, target_names=target_classes, zero_division=0))

if __name__ == '__main__':
    main()
