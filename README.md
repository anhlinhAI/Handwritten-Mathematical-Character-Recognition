# Handwritten Mathematical Symbol Recognition

A deep learning project that recognizes **handwritten mathematical symbols** using a **PyTorch-trained model** and a **Tkinter desktop application** for easy interaction.

---

## Features

- Trained using CNN (DenseNet / custom model) on the [Kaggle Handwritten Math Symbols dataset](https://www.kaggle.com/datasets/xainano/handwrittenmathsymbols)
- Interactive **Tkinter GUI** for:
  - Drawing math symbols directly
  - Uploading a handwritten image from paper for prediction
- Supports loading pretrained model (`.pth` file)
- Clean, modern interface built with `Tkinter` and `PIL`
- Fast and lightweight — runs on CPU

---

## Project Structure

```
├── math_symbol_model.pth           # Trained PyTorch model
├── data/
│   └── (optional) Kaggle dataset files
├── MathApp.py                        # GUI for drawing symbols
├── MathImageApp.py                   # GUI for uploading image from file
├── Math_Model.ipynb                  # Script to train the model
├── requirements.txt
└── README.md
```

---

## Installation

### Clone this repository
```bash
git clone https://github.com/anhlinhAI/Handwritten-Mathematical-Character-Recognition.git
cd Handwritten-Mathematical-Character-Recognition
```

### Install dependencies
```bash
pip install -r requirements.txt
```

> Minimum Python 3.8 and Pillow 10.0+ recommended.

---

## Training the Model

To train your model using the Kaggle dataset:
```python
python train_model.py
```

The dataset can be downloaded automatically:
```python
import kagglehub
path = kagglehub.dataset_download("xainano/handwrittenmathsymbols")
print("Path to dataset:", path)
```

---

## Run the GUI Applications

### ✍️ 1. Draw symbols and recognize them
```bash
python app_draw.py
```
**Features**
- Draw with mouse
- Predict symbol
- Clear canvas

### 📷 2. Upload photo from paper and recognize
```bash
python app_upload.py
```
**Features**
- Upload image (JPG, PNG)
- Auto resize & preprocess
- Predict top symbol

---

## 📦 Example Output

```
Prediction: ∑ (Sigma)
Confidence: 98.3%
```

---

## 🧩 Dependencies

```
torch
torchvision
pillow
opencv-python
numpy
tkinter (built-in)
kagglehub
```

---

## 🏗️ Future Improvements

- [ ] Support multi-symbol expressions
- [ ] Integration with LaTeX converter
- [ ] Export recognition results to MathML / TeX
- [ ] Online version (Flask or Streamlit)

---

## 💡 Credits

- Dataset: [Kaggle – Handwritten Math Symbols](https://www.kaggle.com/datasets/xainano/handwrittenmathsymbols)
- Author: [Anh Linh Nguyen](https://github.com/anhlinhAI)
- Frameworks: PyTorch, Tkinter, Pillow

---

## 📜 License

This project is licensed under the **MIT License** — feel free to use and modify it.

---

> 🎯 *“Turning handwritten math into digital intelligence.”*
