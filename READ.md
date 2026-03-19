# 🧠 Neural Storyteller — Image Captioning with Seq2Seq

A multimodal deep learning model that generates natural language descriptions for images using a **Sequence-to-Sequence (Seq2Seq)** architecture. Built on the **Flickr30k** dataset with a **ResNet-50** encoder and **LSTM** decoder.

> 🚀 **Live Demo:** [Hugging Face Space](https://huggingface.co/spaces/prospect01/neural-storyteller-captioning)

---

## 📌 Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Setup & Installation](#setup--installation)
- [Usage](#usage)
- [Results](#results)
- [Evaluation Metrics](#evaluation-metrics)
- [Deployment](#deployment)

---

## Overview

This project builds an end-to-end image captioning pipeline:

1. **Feature Extraction** — Pre-trained ResNet-50 converts each image into a 2048-dim vector
2. **Text Preprocessing** — Captions are cleaned, tokenized, and a vocabulary is built
3. **Seq2Seq Model** — An encoder-decoder architecture generates captions word by word
4. **Inference** — Greedy Search and Beam Search for caption generation
5. **Evaluation** — BLEU-4, METEOR, ROUGE-L, Precision, Recall, F1
6. **Deployment** — Hosted as a live Streamlit app on Hugging Face Spaces

---

## Dataset

- **Name:** [Flickr30k](https://www.kaggle.com/datasets/adityajn105/flickr30k)
- **Images:** 31,783 photos
- **Captions:** 158,914 human-written descriptions (5 per image)
- **Split:** 80% Train / 10% Validation / 10% Test

---

## Architecture

```
Image
  │
  ▼
ResNet-50 (pretrained, frozen)
  │  2048-dim feature vector
  ▼
Linear Encoder
  │  512-dim hidden state
  ▼
LSTM Decoder  ←─── Word Embeddings
  │
  ▼
Linear → Softmax → Next Word
```

| Component | Details |
|-----------|---------|
| **Encoder** | Linear layer: 2048 → 512 |
| **Decoder** | LSTM with 512 hidden units |
| **Embedding** | Learnable word embeddings |
| **Output** | Linear layer → vocab_size |
| **Loss** | CrossEntropy (with padding ignore) |
| **Optimizer** | Adam |
| **Inference** | Greedy Search + Beam Search |

---

## Project Structure

```
neural-storyteller-seq2seq/
│
├── neural-storyteller-seq2seq.ipynb   # Main Kaggle notebook
├── app.py                             # Streamlit deployment app
├── requirements.txt                   # Python dependencies
├── flickr30k_features.pkl             # Cached ResNet features (generated)
├── seq2seq_model.pth                  # Trained model weights (generated)
└── README.md
```

---

## Setup & Installation

### Prerequisites
- Python 3.8+
- CUDA-compatible GPU (recommended)

### Install Dependencies

```bash
pip install -r requirements.txt
```

### requirements.txt

```
torch
torchvision
pillow
pandas
numpy
tqdm
nltk
scikit-learn
matplotlib
streamlit
```

### Running on Kaggle (Recommended)

1. Go to [Kaggle](https://www.kaggle.com/)
2. Create a new notebook
3. Add the [Flickr30k dataset](https://www.kaggle.com/datasets/adityajn105/flickr30k)
4. Set accelerator to **GPU T4 x2**
5. Upload and run `neural-storyteller-seq2seq.ipynb`

---

## Usage

### Step 1 — Extract Image Features (run once)

```python
# Extracts ResNet-50 features for all 31k images
# Output: flickr30k_features.pkl
python extract_features.py
```

### Step 2 — Train the Model

```python
# Trains Seq2Seq model and saves weights
# Output: seq2seq_model.pth + loss_curve.png
python train.py
```

### Step 3 — Generate Captions

```python
# Greedy Search
caption = greedy_search(model, image_feature)

# Beam Search
caption = beam_search(model, image_feature, beam_width=5)
```

### Step 4 — Run the App Locally

```bash
streamlit run app.py
```

---

## Results

### Sample Captions

| Image | Ground Truth | Model Output |
|-------|-------------|--------------|
| 🖼️ Image 1 | *Two men in hard hats working on a structure* | *Two workers in helmets on a tall building* |
| 🖼️ Image 2 | *A dog running through the grass* | *A brown dog runs across a green field* |
| 🖼️ Image 3 | *A woman in a red jacket skiing* | *A person in red skiing down a snowy hill* |

### Loss Curve

Training and validation loss decreased steadily across epochs, indicating the model learned meaningful image-caption associations without severe overfitting.

---

## Evaluation Metrics

Evaluated on the **test set (10% of Flickr30k — 3,179 images)**:

| Metric | Score |
|--------|-------|
| **BLEU-4** | 0.1729 |
| **Token Precision** | 0.4647 |
| **Token Recall** | 0.4445 |
| **Token F1** | 0.4393 |
| **METEOR** | 0.2207 |
| **ROUGE-L F1** | 0.4069 |

> A BLEU-4 of ~0.17 is a reasonable baseline for a from-scratch Seq2Seq model without attention.

---

## Deployment

The model is deployed as a **Streamlit web app** on Hugging Face Spaces.

🔗 **Live App:** https://huggingface.co/spaces/prospect01/neural-storyteller-captioning

Upload any image → The model generates a natural language caption in real time.

---

## 🛠️ Built With

- [PyTorch](https://pytorch.org/) — Deep learning framework
- [torchvision](https://pytorch.org/vision/) — ResNet-50 feature extraction
- [NLTK](https://www.nltk.org/) — BLEU, METEOR scoring
- [Streamlit](https://streamlit.io/) — Web app deployment
- [Hugging Face Spaces](https://huggingface.co/spaces) — Hosting

---

## 📄 License

This project is for academic/educational purposes as part of a Generative AI assignment.