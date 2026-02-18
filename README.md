# 🧠 Streamlit Sentiment Analyzer (LSTM & BiLSTM)

> Deep Learning–Based Sentiment Analysis Web Application  
> Built using LSTM & Bidirectional LSTM Neural Networks

---

## 📖 Overview

This project is a web-based Sentiment Analysis application powered by **Deep Learning models (LSTM & BiLSTM)** and deployed using **Streamlit**.

The system classifies user-input text into sentiment categories such as:

- Positive
- Neutral
- Negative

Developed as part of an undergraduate thesis (Skripsi), this project demonstrates the integration of:

- Natural Language Processing (NLP)
- Deep Learning for text classification
- Sequence modeling using LSTM & BiLSTM
- Model deployment in a web-based application

---

## 🚀 Key Features

- 🔍 Real-time sentiment prediction
- 🧠 LSTM & Bidirectional LSTM models
- 📊 Text preprocessing pipeline
- ⚡ Fast inference with trained deep learning model
- 💬 Interactive Streamlit UI
- 📁 Modular code structure

---

# 🧠 Model Architecture

## 1️⃣ Text Preprocessing

- Text cleaning
- Lowercasing
- Tokenization
- Stopword removal
- Padding sequences
- Word indexing
- Embedding layer preparation

---

## 2️⃣ Deep Learning Models

### 🔹 LSTM Model

- Embedding Layer
- LSTM Layer
- Dropout Layer
- Dense Output Layer (Softmax)

### 🔹 Bidirectional LSTM Model

- Embedding Layer
- Bidirectional LSTM Layer
- Dropout Layer
- Dense Output Layer (Softmax)

---

## 🔬 Why LSTM & BiLSTM?

LSTM (Long Short-Term Memory) networks are effective for sequential data such as text because they:

- Capture long-term dependencies
- Preserve contextual meaning
- Handle variable-length sequences

Bidirectional LSTM improves performance by:

- Processing sequences in both forward and backward directions
- Capturing contextual dependencies from both sides of a sentence

---

## 📊 Model Evaluation

Evaluation metrics used:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

The BiLSTM model demonstrated improved contextual understanding compared to standard LSTM.

---

## 📂 Project Structure

```
streamlit-sentiment-analyzer/
│
├── app.py
├── requirements.txt
│
├── model/
│   ├── lstm_model.h5
│   ├── bilstm_model.h5
│   └── tokenizer.pkl
│
├── utils/
│   ├── preprocessing.py
│   ├── prediction.py
│   └── model_loader.py
│
└── README.md
```

---

## 🛠 Tech Stack

- Python
- TensorFlow / Keras
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Matplotlib / Seaborn

---

## ▶ Run Locally

1️⃣ Install dependencies:

```bash
pip install -r requirements.txt
```

2️⃣ Run the application:

```bash
streamlit run app.py
```

3️⃣ Open in browser:

```
http://localhost:8501
```

---

## 📈 Example Usage

Input:

```
The service was amazing and I would definitely recommend it!
```

Output:

```
Sentiment: Positive
Confidence Score: 0.94
Model Used: BiLSTM
```

---

## 🎓 Academic Context

This project was developed as part of a thesis research focusing on:

- Comparative performance analysis of LSTM vs BiLSTM
- Deep learning for sentiment classification
- Applied NLP in real-world deployment
- End-to-end ML pipeline development

---

## 🔮 Future Improvements

- Pre-trained embeddings (GloVe / Word2Vec)
- Transformer-based models (BERT)
- Multilingual sentiment analysis
- Cloud deployment
- API integration

---

## 👤 Author

Leon Fadilah  
Undergraduate Thesis – Deep Learning for Sentiment Analysis

---

## ⭐ Research Contribution

This project demonstrates:

- Practical implementation of sequence modeling
- Comparative analysis of recurrent neural network architectures
- Deployment of deep learning models into production-ready web applications
