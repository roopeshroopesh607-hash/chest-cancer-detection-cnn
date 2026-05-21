````markdown
# 🫁 Chest X-Ray Cancer Detection System

A deep learning web application that analyzes chest X-ray images and detects cancer-related abnormalities using a Convolutional Neural Network (CNN), built with TensorFlow and deployed via Streamlit.

> ⚠️ **Disclaimer:** This application is developed for academic and research purposes only. It is not intended for real-world medical diagnosis or clinical use.

---

## 🌐 Web Application Features

- 📤 Upload chest X-ray images (JPG, JPEG, PNG)
- 🤖 Instant binary prediction — **Normal** or **Cancer Detected**
- 📊 Confidence score displayed for each prediction
- 🔴 Abnormal regions automatically highlighted in red using OpenCV
- ⚡ Clean and interactive UI built with Streamlit

---

## 🧠 Model Architecture

| Layer | Details |
|-------|---------|
| Input | 128 × 128 × 3 (RGB) |
| Conv2D | 32 filters, 3×3, ReLU |
| MaxPooling2D | 2×2 |
| Conv2D | 64 filters, 3×3, ReLU |
| MaxPooling2D | 2×2 |
| Flatten | — |
| Dense | 128 units, ReLU |
| Dropout | 0.5 |
| Output | 1 unit, Sigmoid (Binary Classification) |

- **Optimizer:** Adam
- **Loss Function:** Binary Crossentropy
- **Epochs:** 8
- **Batch Size:** 16
- **Input Image Size:** 128 × 128

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python |
| Deep Learning | TensorFlow 2.20.0 / Keras 3.13.0 |
| Web App | Streamlit 1.52.2 |
| Image Processing | OpenCV 4.12.0, Pillow 12.1.0 |
| Data Handling | NumPy 2.4.1 |
| Visualization | Matplotlib 3.10.8 |
| IDE | PyCharm |

---

## 🗂️ Dataset Structure

```
chest_xray/
├── train/     ← Training images
├── val/       ← Validation images
└── test/      ← Test images
```

> Dataset not included in this repository due to size and licensing.
> Place your dataset in the above folder structure before training.

---

## 🚀 How to Run

### 1. Clone the repository
```
git clone https://github.com/roopeshroopesh607-hash/chest-cancer-detection-cnn.git
cd chest-cancer-detection-cnn
```

### 2. Install dependencies
```
pip install -r requirements.txt
```

### 3. Add your dataset
Place chest X-ray images inside:
```
chest_xray/train/
chest_xray/val/
chest_xray/test/
```

### 4. Train the model
```
python train_model.py
```
This generates `chest_cancer_model.h5` in your project folder.

### 5. Run the web app
```
streamlit run app.py
```
Then open `http://localhost:8501` in your browser.

---

## 📂 Project Structure

```
chest-cancer-detection-cnn/
├── app.py              # Streamlit web app — upload, predict, highlight
├── train_model.py      # CNN model training script
├── requirements.txt    # All Python dependencies
├── .gitignore          # Excludes dataset, model, venv
└── README.md           # Project documentation
```

---

## 🔴 Abnormal Region Highlighting

When cancer is detected, the app uses **OpenCV** to:
1. Convert image to grayscale and apply histogram equalization
2. Threshold bright regions (intensity > 200)
3. Apply morphological operations to clean noise
4. Overlay a red mask on suspicious regions

> **Note:** Highlighted regions may include the diaphragm and surrounding chest structures as highlighting is based on visual intensity patterns, not exact cancer localization.

---

## 👤 Author

**J S Roopesh**
[GitHub](https://github.com/roopeshroopesh607-hash)

---

## 📄 License

This project is developed for academic and portfolio purposes only.
````
