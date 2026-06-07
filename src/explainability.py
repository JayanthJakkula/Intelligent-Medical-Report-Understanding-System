import os
import json
import torch
import re
import pandas as pd
import numpy as np

# Import models
try:
    from src.models import SelfAttentionModel
except ImportError:
    from models import SelfAttentionModel

# Set up paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')

VOCAB_JSON_PATH = os.path.join(DATA_DIR, 'vocab.json')
CLASS_MAPPING_PATH = os.path.join(DATA_DIR, 'class_mapping.json')
ATTENTION_MODEL_PATH = os.path.join(DATA_DIR, 'attention_model.pth')

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

class ClinicalExplainer:
    def __init__(self, device='cpu'):
        self.device = torch.device(device)
        
        # Load vocab
        with open(VOCAB_JSON_PATH, 'r', encoding='utf-8') as f:
            vocab_data = json.load(f)
        self.vocab = vocab_data['vocab']
        self.inv_vocab = {v: k for k, v in self.vocab.items()}
        
        # Load class mapping
        with open(CLASS_MAPPING_PATH, 'r', encoding='utf-8') as f:
            mapping_data = json.load(f)
        self.class_to_idx = mapping_data['class_to_idx']
        self.idx_to_class = {int(k): v for k, v in mapping_data['idx_to_class'].items()}
        
        # Initialize model
        vocab_size = len(self.vocab)
        num_classes = len(self.class_to_idx)
        
        self.model = SelfAttentionModel(
            vocab_size=vocab_size,
            embed_dim=128,
            num_heads=4,
            hidden_dim=64,
            num_classes=num_classes,
            max_len=256
        ).to(self.device)
        
        # Load weights
        self.model.load_state_dict(torch.load(ATTENTION_MODEL_PATH, map_location=self.device))
        self.model.eval()
        
    def analyze_report(self, raw_report_text):
        """
        Analyzes a raw medical report, predicts specialty, confidence, 
        and extracts token-level attention and gradient importances.
        """
        cleaned_text = clean_text(raw_report_text)
        words = cleaned_text.split()
        
        if len(words) == 0:
            return None
            
        # Map to IDs
        ids = [self.vocab.get(w, self.vocab.get("<UNK>", 1)) for w in words]
        
        # Pad / Truncate (max_len = 256)
        max_len = 256
        seq_len = min(len(ids), max_len)
        
        ids_padded = ids.copy()
        mask = [1] * seq_len
        
        if len(ids_padded) < max_len:
            mask = mask + [0] * (max_len - len(ids_padded))
            ids_padded = ids_padded + [self.vocab.get("<PAD>", 0)] * (max_len - len(ids_padded))
        else:
            ids_padded = ids_padded[:max_len]
            mask = mask[:max_len]
            
        # Convert to tensor
        ids_tensor = torch.tensor([ids_padded], dtype=torch.long).to(self.device)
        mask_tensor = torch.tensor([mask], dtype=torch.long).to(self.device)
        
        # 1. Forward pass for prediction & attention
        # Enable gradients for saliency map
        self.model.zero_grad()
        
        # We need embeddings for gradients
        # Hook/Intercept embedding output
        embeddings = self.model.embedding(ids_tensor)
        embeddings = embeddings * (128 ** 0.5) # scaling
        embeddings.requires_grad_()
        embeddings.retain_grad()
        
        # Run through positional encoder and rest of model
        x_pe = self.model.pos_encoder(embeddings)
        attn_out, attn_weights = self.model.attention(x_pe, mask_tensor)
        pooled = torch.mean(attn_out, dim=1)
        logits = self.model.fc2(self.model.relu(self.model.fc1(pooled)))
        
        probs = torch.softmax(logits, dim=-1)[0]
        confidence, pred_class_idx = torch.max(probs, dim=-1)
        
        # 2. Gradient-based Saliency map
        # Backprop predicted class score to inputs
        pred_logit = logits[0, pred_class_idx]
        pred_logit.backward(retain_graph=True)
        
        # L2 norm of gradients on embeddings: shape (max_len,)
        saliency = torch.norm(embeddings.grad[0], dim=-1).cpu().numpy()
        
        # 3. Attention Weight Extraction
        # attn_weights shape: (1, num_heads, seq_len, seq_len)
        # Average across heads
        attn_heads_avg = torch.mean(attn_weights[0], dim=0)  # (seq_len, seq_len)
        
        # Sum/Mean attention received by each key token (column dimension)
        # Importance of token j is how much attention all other tokens pay to it
        attn_received = torch.mean(attn_heads_avg, dim=0).detach().cpu().numpy()  # (seq_len,)
        
        # Limit to the actual sequence length (non-padded)
        attn_received = attn_received[:seq_len]
        saliency = saliency[:seq_len]
        actual_words = words[:seq_len]
        
        # Min-max normalization for visualization
        if len(attn_received) > 0:
            a_min, a_max = attn_received.min(), attn_received.max()
            if a_max > a_min:
                attn_norm = (attn_received - a_min) / (a_max - a_min)
            else:
                attn_norm = np.ones_like(attn_received)
                
            s_min, s_max = saliency.min(), saliency.max()
            if s_max > s_min:
                saliency_norm = (saliency - s_min) / (s_max - s_min)
            else:
                saliency_norm = np.ones_like(saliency)
        else:
            attn_norm = np.array([])
            saliency_norm = np.array([])
            
        # Combine into word statistics dataframe
        word_analysis = []
        for i in range(seq_len):
            word_analysis.append({
                'word': actual_words[i],
                'raw_attention': float(attn_received[i]),
                'norm_attention': float(attn_norm[i]),
                'raw_saliency': float(saliency[i]),
                'norm_saliency': float(saliency_norm[i]),
                'importance': float(0.5 * attn_norm[i] + 0.5 * saliency_norm[i]) # combined metric
            })
            
        df_analysis = pd.DataFrame(word_analysis)
        
        # Extract top diagnostic words
        top_words = []
        if not df_analysis.empty:
            # Sort by importance and drop duplicates to get unique keywords
            df_unique = df_analysis.drop_duplicates(subset=['word'])
            top_words = df_unique.sort_values(by='importance', ascending=False).head(15).to_dict('records')
            
        return {
            'predicted_specialty': self.idx_to_class[int(pred_class_idx.item())],
            'confidence': float(confidence.item()),
            'probabilities': {self.idx_to_class[i]: float(probs[i].item()) for i in range(len(self.idx_to_class))},
            'word_analysis': word_analysis,
            'top_diagnostic_words': top_words,
            'attention_matrix': attn_heads_avg[:seq_len, :seq_len].detach().cpu().numpy().tolist()
        }

if __name__ == '__main__':
    # Test clinical explainer with a cardiology report snippet
    explainer = ClinicalExplainer()
    sample_text = "The patient is a 54-year-old male presenting with chest pain. Electrocardiogram reveals ST segment elevation. Diagnosed with coronary artery disease and myocardial infarction."
    result = explainer.analyze_report(sample_text)
    if result:
        print(f"Predicted Specialty: {result['predicted_specialty']} ({result['confidence']*100:.2f}%)")
        print("\nTop Diagnostic Words:")
        for r in result['top_diagnostic_words'][:5]:
            print(f"  {r['word']}: importance {r['importance']:.3f} (attn: {r['norm_attention']:.3f}, saliency: {r['norm_saliency']:.3f})")
