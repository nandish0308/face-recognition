# 🧠 Advanced Face Recognition System (Python)

A deep learning-based face recognition system using **MTCNN** for detection and **FaceNet** for embeddings. Supports real-time recognition via webcam.

---

## 🚀 Features

- 🔍 Face detection using MTCNN
- 🧠 Face embeddings using FaceNet
- 📸 Real-time webcam recognition
- 🎯 Cosine similarity matching
- 🧩 Easy to extend with new faces

---

## 📂 Project Structure
project/
│
├── main.py # Main face recognition script
├── requirements.txt # Dependencies
├── README.md # Project documentation
├── alice.jpg # Sample known face
├── bob.jpg # Sample known face

---

## ⚙️ Installation

### 1. Clone the repository
```bash
git clone https://github.com/your-username/face-recognition.git
cd face-recognition


### 2. Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate     # Linux / Mac
venv\Scripts\activate        # Windows

### 3. Install dependencies
pip install -r requirements.txt

### Usage
### 1. Add known faces

Place images in the project folder and update:

images = {
    "Alice": "alice.jpg",
    "Bob": "bob.jpg"
}

### 2. Run the program
python main.py

### 3. Controls
Press Q to quit webcam