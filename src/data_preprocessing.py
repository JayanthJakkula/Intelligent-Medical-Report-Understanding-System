import os
import io
import re
import json
import requests
import pandas as pd
from collections import Counter

# Set up paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
SRC_DIR = os.path.join(BASE_DIR, 'src')

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(SRC_DIR, exist_ok=True)

CSV_PATH = os.path.join(DATA_DIR, 'mtsamples.csv')
CLEANED_CSV_PATH = os.path.join(DATA_DIR, 'cleaned_data.csv')
VOCAB_JSON_PATH = os.path.join(DATA_DIR, 'vocab.json')

# Stopwords lists to extract meaningful medical terms
ENGLISH_STOPWORDS = set([
    'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', "you're", "you've", "you'll", "you'd",
    'your', 'yours', 'yourself', 'yourselves', 'he', 'him', 'his', 'himself', 'she', "she's", 'her', 'hers',
    'herself', 'it', "it's", 'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves', 'what', 'which',
    'who', 'whom', 'this', 'that', "that'll", 'these', 'those', 'am', 'is', 'are', 'was', 'were', 'be', 'been',
    'being', 'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if',
    'or', 'because', 'as', 'until', 'while', 'of', 'at', 'by', 'for', 'with', 'about', 'against', 'between',
    'into', 'through', 'during', 'before', 'after', 'above', 'below', 'to', 'from', 'up', 'down', 'in', 'out',
    'on', 'off', 'over', 'under', 'again', 'further', 'then', 'once', 'here', 'there', 'when', 'where', 'why',
    'how', 'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not',
    'only', 'own', 'same', 'so', 'than', 'too', 'very', 's', 't', 'can', 'will', 'just', 'don', "don't", 'should',
    "should've", 'now', 'd', 'll', 'm', 'o', 're', 've', 'y', 'ain', 'aren', "aren't", 'couldn', "couldn't",
    'didn', "didn't", 'doesn', "doesn't", 'hadn', "hadn't", 'hasn', "hasn't", 'haven', "haven't", 'isn', "isn't",
    'ma', 'mightn', "mightn't", 'mustn', "mustn't", 'needn', "needn't", 'shan', "shan't", 'shouldn', "shouldn't",
    'wasn', "wasn't", 'weren', "weren't", 'won', "won't", 'wouldn', "wouldn't"
])

CLINICAL_STOPWORDS = set([
    'patient', 'history', 'procedure', 'performed', 'diagnosis', 'reports', 'rt', 'lt', 'left', 'right',
    'showed', 'normal', 'within', 'indicates', 'revealed', 'placed', 'using', 'used', 'obtained', 'denies',
    'present', 'well', 'prior', 'also', 'without', 'reveals', 'seen', 'tolerated', 'postoperative', 'preoperative',
    'preop', 'postop', 'noted', 'examination', 'findings', 'negative', 'positive', 'medical', 'clinical',
    'discharged', 'admitted', 'date', 'dictated', 'transcribed', 'physician', 'hospital', 'care', 'room',
    'daily', 'minutes', 'status', 'given', 'dr', 'p.m.', 'a.m.', 'done', 'follows', 'obtained', 'none'
])

ALL_STOPWORDS = ENGLISH_STOPWORDS.union(CLINICAL_STOPWORDS)

def download_dataset():
    if not os.path.exists(CSV_PATH):
        print("Dataset not found locally. Downloading from GitHub...")
        url = 'https://raw.githubusercontent.com/singla007/MTSamples/master/mtsamples.csv'
        r = requests.get(url, headers={'User-Agent': 'Mozilla/5.0'})
        if r.status_code == 200:
            with open(CSV_PATH, 'w', encoding='utf-8') as f:
                f.write(r.text)
            print("Download successful and dataset saved.")
        else:
            raise Exception(f"Failed to download dataset. Status code: {r.status_code}")
    else:
        print("Dataset already exists locally.")

def clean_text(text):
    if not isinstance(text, str):
        return ""
    # Lowercase
    text = text.lower()
    # Remove punctuation & numbers
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    # Collapse multiple spaces
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def perform_text_analysis():
    print("--- Task 1: Medical Text Analysis ---")
    df = pd.read_csv(CSV_PATH)
    
    # Strip spaces from columns explicitly
    for col in df.columns:
        df[col] = df[col].astype(str).str.strip()
            
    # 1. Total reports
    num_reports = len(df)
    print(f"Total number of reports: {num_reports}")
    
    # 2. Specialty distribution
    specialty_counts = df['medical_specialty'].value_counts()
    print("\nSpecialty Distribution (Top 10):")
    print(specialty_counts.head(10))
    
    # 3. Most common medical terms (across all transcriptions)
    print("\nExtracting most common medical terms...")
    all_words = []
    for text in df['transcription'].dropna():
        cleaned = clean_text(text)
        words = [w for w in cleaned.split() if w not in ALL_STOPWORDS and len(w) > 2]
        all_words.extend(words)
        
    word_counts = Counter(all_words)
    print("\nMost Common Medical Terms (Top 30):")
    for word, freq in word_counts.most_common(30):
        print(f"  {word}: {freq}")
        
    return num_reports, specialty_counts, word_counts

def build_vocabulary(df_cleaned):
    print("\n--- Task 2: Medical Vocabulary Builder ---")
    
    # Get all words from target transcriptions
    all_words = []
    for text in df_cleaned['clean_transcription']:
        all_words.extend(text.split())
        
    word_counts = Counter(all_words)
    
    # Build vocabulary mapping (0: PAD, 1: UNK, then words by frequency)
    vocab = {"<PAD>": 0, "<UNK>": 1}
    vocab_freq = {"<PAD>": 0, "<UNK>": 0}
    
    # We only keep words appearing at least 2 times to prevent overfitting
    idx = 2
    for word, freq in word_counts.most_common():
        if freq >= 2:
            vocab[word] = idx
            vocab_freq[word] = freq
            idx += 1
            
    print(f"Vocabulary Size: {len(vocab)} words (minimum frequency of 2)")
    
    with open(VOCAB_JSON_PATH, 'w', encoding='utf-8') as f:
        json.dump({"vocab": vocab, "freq": vocab_freq}, f, indent=4)
    print(f"Vocabulary saved to {VOCAB_JSON_PATH}")
    return vocab

def prepare_cleaned_dataset():
    print("\nPreparing cleaned dataset for target specialties...")
    df = pd.read_csv(CSV_PATH)
    
    # Strip spaces from columns explicitly
    for col in df.columns:
        df[col] = df[col].astype(str).str.strip()
            
    # Drop rows with missing transcription or specialty
    df = df.dropna(subset=['transcription', 'medical_specialty'])
    # Clean nan strings that astype(str) might have created
    df = df[df['transcription'] != 'nan']
    df = df[df['medical_specialty'] != 'nan']
    
    # Filter to 5 target specialties
    specialty_mapping = {
        'Cardiovascular / Pulmonary': 'Cardiology',
        'Neurology': 'Neurology',
        'Orthopedic': 'Orthopedics',
        'Radiology': 'Radiology',
        'Dermatology': 'Dermatology'
    }
    
    df_filtered = df[df['medical_specialty'].isin(specialty_mapping.keys())].copy()
    df_filtered['target_specialty'] = df_filtered['medical_specialty'].map(specialty_mapping)
    
    # Clean transcriptions
    df_filtered['clean_transcription'] = df_filtered['transcription'].apply(clean_text)
    
    # Remove empty transcriptions
    df_filtered = df_filtered[df_filtered['clean_transcription'] != ""]
    
    print(f"Cleaned target dataset size: {len(df_filtered)} reports")
    print(df_filtered['target_specialty'].value_counts())
    
    df_filtered.to_csv(CLEANED_CSV_PATH, index=False)
    print(f"Cleaned dataset saved to {CLEANED_CSV_PATH}")
    
    return df_filtered

if __name__ == '__main__':
    download_dataset()
    num_reports, specialty_counts, word_counts = perform_text_analysis()
    df_cleaned = prepare_cleaned_dataset()
    build_vocabulary(df_cleaned)
