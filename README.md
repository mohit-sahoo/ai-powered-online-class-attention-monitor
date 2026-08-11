# 🎓 AI-Powered Online Class Attention Monitor

An AI-powered real-time system that analyzes facial expressions during online classes to estimate a student's emotional state and attention level.

The system combines **Convolutional Neural Networks (CNNs)** for facial emotion recognition with **Long Short-Term Memory (LSTM)** networks for temporal attention analysis.

It is designed as a prototype to help teachers understand whether students appear **Attentive, Confused, or Distracted** during online learning sessions.

---

## 🚀 Project Overview

Online classes make it difficult for teachers to understand whether students are actively engaged, confused, or distracted.

This project addresses that challenge by analyzing facial expressions from a student's webcam in real time.

The system follows a two-stage deep learning pipeline:

```text
Webcam
   │
   ▼
Face Detection
   │
   ▼
CNN Emotion Classifier
   │
   ▼
7 Emotion Probabilities
   │
   ▼
10-Frame Emotion Sequence
   │
   ▼
LSTM Temporal Model
   │
   ▼
Attention Classification
   │
   ├── Attentive
   ├── Confused
   └── Distracted


   🎭 Emotion Classes

The CNN classifies facial expressions into seven categories:

#	Emotion
1	Angry
2	Disgust
3	Fear
4	Happy
5	Neutral
6	Sad
7	Surprise

The emotion classifier was trained using the FER2013 dataset.

🧠 Attention Analysis

The LSTM model analyzes a sequence of 10 consecutive CNN emotion predictions.

The attention categories used in this prototype are:

Attention State	Description
🟢 Attentive	Student appears engaged
🟠 Confused	Student may be experiencing difficulty or uncertainty
🔴 Distracted	Student may appear disengaged or distracted

🏗️ System Architecture
                    ┌──────────────────┐
                    │     Webcam       │
                    └────────┬─────────┘
                             │
                             ▼
                    ┌──────────────────┐
                    │  Face Detection  │
                    │     OpenCV       │
                    └────────┬─────────┘
                             │
                             ▼
                    ┌──────────────────┐
                    │  Face Preprocess │
                    │    48 × 48 × 1   │
                    └────────┬─────────┘
                             │
                             ▼
                  ┌──────────────────────┐
                  │ CNN Emotion Classifier│
                  └──────────┬───────────┘
                             │
                             ▼
                 ┌────────────────────────┐
                 │ 7 Emotion Probabilities│
                 └───────────┬────────────┘
                             │
                     10-frame buffer
                             │
                             ▼
                  ┌──────────────────────┐
                  │   LSTM Attention     │
                  │      Model           │
                  └──────────┬───────────┘
                             │
                             ▼
                ┌──────────────────────────┐
                │   Attention Prediction   │
                ├──────────────────────────┤
                │ 🟢 Attentive             │
                │ 🟠 Confused              │
                │ 🔴 Distracted            │
                └──────────────────────────┘

📊 Model Performance
CNN Emotion Classification

The CNN achieved approximately:

Metric	Result
Test Accuracy	65%
Best Validation Accuracy	~65.17%
Class-wise Performance
Emotion	Precision	Recall	F1-Score
Angry	0.57	0.60	0.59
Disgust	0.68	0.35	0.46
Fear	0.53	0.35	0.42
Happy	0.86	0.88	0.87
Neutral	0.55	0.70	0.62
Sad	0.53	0.50	0.52
Surprise	0.73	0.80	0.76

The strongest emotion class was Happy, while Fear and Disgust were more challenging classes.

LSTM Attention Performance

The LSTM achieved approximately:

Validation Accuracy: 98.61%

However, this result is based on generated attention labels derived from emotion predictions, not manually annotated real-world classroom attention data.

Therefore, the result demonstrates the model's ability to learn the prototype's attention-labeling scheme rather than proving 98.61% real-world attention detection accuracy.

🛠️ Technologies Used
Programming
Python
Deep Learning
TensorFlow
Keras
CNN
LSTM
Computer Vision
OpenCV
Data Science
NumPy
Pandas
Matplotlib
Seaborn
Machine Learning
Scikit-learn
Development
VS Code
Git
GitHub
⚙️ Installation
1. Clone the repository
git clone https://github.com/mohit-sahoo/ai-powered-online-class-attention-monitor.git
cd ai-powered-online-class-attention-monitor
2. Create a virtual environment
Windows
python -m venv emotion_env

Activate it:

emotion_env\Scripts\activate
3. Install dependencies
pip install -r requirements.txt
▶️ Run the Application

After installing the dependencies:

python webcam_demo.py

The webcam will open automatically.
Make sure your computer has a working webcam.

Stop the application
Press: Q or ESC

👨‍💻 Author
Mohit Sahoo
B.Tech — Computer Science & Engineering (AI/ML)
ITER, SOA University