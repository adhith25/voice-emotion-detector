🎙️ AI Voice Emotion Detector

An interactive Speech Emotion Recognition (SER) system that analyzes audio input and predicts the speaker’s emotional state using Machine Learning.

Supports MP3, MP4, and WAV formats with automatic conversion and dynamic UI theme changes based on detected emotion.

🚀 Features:

🎧 Upload audio files (.mp3, .mp4, .wav)

🔄 Automatic conversion to WAV

🧠 Multi-class emotion classification

📊 Confidence score & full probability distribution

🎨 Dynamic UI theme based on detected emotion

📈 Model evaluation metrics (Accuracy, Confusion Matrix, Cross-Validation)

🗂️ Trained using multiple datasets for better generalization

🧠 Emotions Detected:

😊 Happy

😢 Sad

😠 Angry

😨 Fear

😐 Neutral

🤢 Disgust

📊 Datasets Used

CREMA-D – Crowd-sourced emotional speech dataset

RAVDESS – Ryerson Audio-Visual Database of Emotional Speech and Song

Only common emotions between both datasets were used to ensure label consistency.

🏗️ System Architecture
User Upload
     ↓
File Validation
     ↓
MP3/MP4 → WAV Conversion
     ↓
Feature Extraction (MFCC, Chroma, ZCR)
     ↓
Feature Aggregation
     ↓
Random Forest Classifier
     ↓
Emotion Prediction + Confidence
     ↓
Dynamic UI Rendering
🛠️ Tech Stack

Backend / ML

Python

Librosa

Scikit-learn

NumPy

Pandas

Joblib

Pydub

FFmpeg

Frontend

Streamlit

Dynamic Theme Rendering

Probability Visualization

📂 Project Structure
voice-emotion-detector/
│
├── app.py
├── src/
│   ├── features.py
│   ├── train.py
│   ├── predict.py
│
├── models/
│   └── emotion_model.pkl
│
├── data/
│   └── raw/
│
├── requirements.txt
├── README.md
└── .gitignore

📈 Model Evaluation:

Train/Test Split: 80/20

5-Fold Cross Validation

Metrics:

Accuracy

Precision

Recall

F1-score

Confusion Matrix

Expected accuracy: 70–85% depending on dataset combination.

🎨 UI Behavior

Displays detected emotion prominently

Shows confidence score (%)

Displays probability distribution chart

Changes theme color dynamically based on detected emotion

🔍 How It Works

Audio file is uploaded

Converted to WAV (if needed)

Extracts:

40 MFCC features

Chroma features

Zero Crossing Rate

Features are aggregated (mean)

Random Forest classifier predicts emotion

Confidence score and probabilities are displayed

🚀 Future Improvements:

🎙 Real-time microphone emotion detection

🧠 Deep learning (CNN/LSTM) implementation

📊 Emotion intensity analysis

🌍 Multi-language support

🐳 Dockerized deployment

💼 Resume Description

Developed a multi-dataset Speech Emotion Recognition system using MFCC-based feature extraction and Random Forest classifier trained on CREMA-D and RAVDESS datasets. Implemented probabilistic prediction, confidence scoring, and emotion-reactive UI using Streamlit.

❤️ Acknowledgements

CREMA-D Dataset

RAVDESS Dataset

Librosa

Scikit-learn

📜 License

This project is for educational and research purposes.