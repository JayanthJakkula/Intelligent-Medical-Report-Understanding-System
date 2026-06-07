# Intelligent Medical Report Understanding System (Healthcare NLP)

An explainable clinical text classification system designed to analyze doctor reports, classify them into major medical specialties, and explain the classification decisions using custom self-attention mechanisms and gradient-based attribution.

## Features

1.  **Medical Text Preprocessing & EDA (Task 1 & 2)**
    *   Automatic download and cleaning of the Medical Transcriptions dataset (`mtsamples.csv`).
    *   Extracts reporting statistics, specialty distributions, and the most common clinical terms (removing stopwords).
    *   Builds a custom medical vocabulary file (`vocab.json`) mapping terms to integer IDs with frequencies.
2.  **PyTorch Deep Learning Classifiers (Task 3 & 4)**
    *   **Baseline Model**: A lightweight average-pooling embedding network (`Embedding -> AveragePooling -> Dense -> Output`).
    *   **Self-Attention Model**: A sequence model incorporating sinusoidal positional encodings and a custom Multi-Head Self-Attention layer implemented from scratch.
3.  **Sinusoidal Positional Encodings (Task 5)**
    *   Custom implementations of positional encodings built completely from scratch using sinusoidal functions.
    *   Visualizes both **Sentence Position** and **Token Position** encodings across embedding dimensions.
4.  **Diagnostic Importance Analysis (Task 6)**
    *   Extracts token-level self-attention weights to find words the model paid attention to.
    *   Computes gradient-based saliency scores (L2 norm of the gradients of the predicted class score with respect to input embeddings) for feature attribution.
    *   Combines both attributions into a unified importance score to highlight crucial medical terms (e.g., *electrocardiogram*, *headache*, *biopsy*).
5.  **Interactive Explainable Dashboard (Task 7 & Bonus)**
    *   Upload or paste medical transcription reports.
    *   Pre-loaded sample reports for Cardiology, Neurology, Orthopedics, Radiology, and Dermatology.
    *   Confidence scores and class predictions from both models.
    *   **Attention Map**: Highlighting terms in the medical text where background opacity is proportional to attribution.
    *   Heatmap plots of Sentence and Token Positional Encodings.
    *   **Clinical PDF Export**: Instantly compiles and downloads a formatted PDF report with patient findings, predictions, and attribution details.

---

## File Structure

```
├── data/
│   ├── mtsamples.csv               # Downloaded source dataset
│   ├── cleaned_data.csv            # Cleaned data for the 5 target specialties
│   ├── vocab.json                  # Word vocabulary with frequencies
│   ├── class_mapping.json          # Target class mappings
│   ├── baseline_model.pth          # Trained Baseline weights
│   └── attention_model.pth          # Trained Self-Attention weights
├── src/
│   ├── data_preprocessing.py       # Data download, cleaning, EDA, and vocab builder
│   ├── models.py                   # Custom PyTorch architectures & Positional Encodings
│   ├── train.py                    # Training and validation script
│   ├── explainability.py           # Gradient-based saliency & attention weight extraction
│   └── pdf_generator.py            # PDF report generator using reportlab
├── app.py                          # Streamlit interactive dashboard
└── README.md                       # Setup and running instructions
```

---

## Running the Project

### 1. Prerequisites
Ensure Python is installed, along with the required libraries. They are already installed in this workspace, but you can install them using:
```bash
pip install torch pandas numpy scikit-learn streamlit plotly reportlab requests
```

### 2. Preprocess and Train the Models
To process the data, generate the vocabulary, and train the classifiers, run:
```bash
python src/train.py
```
This script will:
- Clean and filter the dataset.
- Perform the stratified train/test split.
- Train both the Baseline and Self-Attention models for 15 epochs.
- Output validation performance metrics (Accuracy, Precision, Recall, F1).
- Save weights to the `data/` directory.

*(Note: Preprocessing and training have already been successfully executed and saved in this workspace.)*

### 3. Launch the Dashboard
Run the Streamlit application:
```bash
streamlit run app.py
```
This will launch a local server and open the dashboard in your default web browser (typically at `http://localhost:8501`).
You can upload a `.txt` file, paste your own report, or choose from one of the pre-loaded sample cases to test the analysis, view the interactive attention maps, examine the positional encodings, and download custom PDF reports.
