# 🔐 Face Recognition Security System

A real-time face recognition desktop app that works like a **smartphone face unlock** — it identifies whether the person in front of the camera is the registered owner or a stranger.

## ✨ Features
- Register your face as the device owner (captures 5 samples)
- Real-time webcam feed with bounding boxes
- ✅ Owner → "UNLOCKED" (green)
- ❌ Stranger → "ACCESS DENIED" (red)
- Phone-style lock screen UI
- Dual engine: uses `face_recognition` (best) or OpenCV Haar fallback

## 🚀 Quick Start

### Option A – Full accuracy (recommended)
```bash
pip install cmake dlib face_recognition
pip install opencv-python Pillow numpy
python face_app.py
```

### Option B – Basic (no cmake/dlib needed)
```bash
pip install opencv-python Pillow numpy
python face_app.py
# App will auto-use OpenCV Haar cascades as fallback
```

## 📁 File Structure
```
face_recognition/
├── face_app.py         # Main GUI application
├── requirements.txt
└── face_data/          # Created automatically
    └── owner_encodings.pkl
```

## 🎮 How to Use
1. Launch the app: `python face_app.py`
2. Click **👤 Register Owner Face**
   - Look directly at the camera
   - App captures 5 samples automatically (~5 seconds)
3. Click **🔍 Start Face Scan**
   - Your face → 🔓 UNLOCKED
   - Others' faces → 🚫 ACCESS DENIED
4. Click **⏹ Stop Camera** when done
5. Use **🗑 Clear Owner Data** to reset and re-register

## 🧠 How It Works
| Step | Description |
|---|---|
| Registration | Captures 5 face encodings from webcam |
| Encoding | 128-dimensional face embedding per face |
| Matching | Euclidean distance < 0.45 → Owner |
| Threshold | Tuned to balance security vs convenience |

## 🔧 Troubleshooting
| Issue | Fix |
|---|---|
| Camera not opening | Check webcam connection & permissions |
| Poor recognition | Register in good lighting, multiple angles |
| dlib install fails | Use Option B (OpenCV fallback) |
| Slow on older PCs | Normal with Haar cascade; face_recognition is faster |
