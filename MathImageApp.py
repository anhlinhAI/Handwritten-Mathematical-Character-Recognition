"""
math_symbol_image_app.py
Ứng dụng Tkinter nhận ảnh ký hiệu toán học viết tay để dự đoán bằng mô hình PyTorch.
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk, ImageOps
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
import numpy as np
import os

# ----------- Cấu hình mặc định -------------
DEFAULT_MODEL_PATH = "math_symbol_model.pth"
IMAGE_SIZE = 64  # kích thước đầu vào của model
# -------------------------------------------

# ----------- Kiến trúc mô hình (giống lúc training) -------------
def build_model_with_classes(num_classes):
    class Model(nn.Module):
        def __init__(self, num_classes):
            super(Model, self).__init__()
            self.model = nn.Sequential(
                nn.Conv2d(1, 32, 3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2, 2),
                nn.Conv2d(32, 64, 3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2, 2),
                nn.Conv2d(64, 128, 3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2, 2),
                nn.Flatten(),
                nn.Linear(128 * 8 * 8, 256),
                nn.ReLU(),
                nn.Dropout(0.4),
                nn.Linear(256, num_classes)
            )

        def forward(self, x):
            return self.model(x)
    return Model(num_classes)

# ----------- Ứng dụng GUI -------------
class MathSymbolImageApp:
    def __init__(self, root):
        self.root = root
        root.title("Math Symbol Recognizer (Image Upload)")
        root.geometry("800x500")
        root.resizable(False, False)

        # Tkinter style
        style = ttk.Style()
        style.theme_use('clam')

        # Variables
        self.model = None
        self.class_names = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.image_path = None
        self.display_image = None

        # === LEFT FRAME: Image Display ===
        self.left_frame = ttk.Frame(root)
        self.left_frame.place(x=20, y=20, width=380, height=460)

        ttk.Label(self.left_frame, text="Ảnh ký hiệu toán học", font=("Segoe UI", 12, "bold")).pack(anchor="center", pady=(10,5))
        self.image_label = ttk.Label(self.left_frame, text="(Chưa có ảnh)", anchor="center")
        self.image_label.pack(padx=10, pady=10, fill="both", expand=True, ipadx=10, ipady=10)

        ttk.Button(self.left_frame, text="Chọn ảnh...", command=self.browse_image).pack(pady=(5,10))

        # === RIGHT FRAME: Controls and results ===
        self.right_frame = ttk.Frame(root)
        self.right_frame.place(x=420, y=20, width=360, height=460)

        ttk.Label(self.right_frame, text="Model file (.pth):", font=("Segoe UI", 10)).pack(anchor="w", padx=8, pady=(8,0))
        self.model_path_var = tk.StringVar(value=DEFAULT_MODEL_PATH)
        entry_frame = ttk.Frame(self.right_frame)
        entry_frame.pack(fill="x", padx=8)
        self.model_entry = ttk.Entry(entry_frame, textvariable=self.model_path_var)
        self.model_entry.pack(side="left", fill="x", expand=True)
        ttk.Button(entry_frame, text="Chọn...", command=self.browse_model).pack(side="left", padx=6)

        ttk.Button(self.right_frame, text="Tải mô hình", command=self.load_model).pack(padx=8, pady=(10,6), fill="x")

        ttk.Separator(self.right_frame, orient="horizontal").pack(fill="x", padx=8, pady=6)

        ttk.Button(self.right_frame, text="Dự đoán (Predict)", command=self.predict).pack(padx=8, pady=(8,6), fill="x")

        ttk.Separator(self.right_frame, orient="horizontal").pack(fill="x", padx=8, pady=6)

        ttk.Label(self.right_frame, text="Kết quả nhận dạng:", font=("Segoe UI", 11, "bold")).pack(anchor="w", padx=8)
        self.result_var = tk.StringVar(value="—")
        self.result_label = ttk.Label(self.right_frame, textvariable=self.result_var, font=("Segoe UI", 22), foreground="#1a73e8")
        self.result_label.pack(anchor="center", pady=(8,6))

        ttk.Label(self.right_frame, text="Top 3 dự đoán:").pack(anchor="w", padx=8)
        self.top3_text = tk.Text(self.right_frame, height=6, width=35)
        self.top3_text.pack(padx=8, pady=(4,6))

        self.status_var = tk.StringVar(value="Mô hình chưa được tải.")
        ttk.Label(self.right_frame, textvariable=self.status_var, foreground="#666").pack(anchor="w", padx=8, pady=(6,0))

    # ----------- Image selection ----------
    def browse_image(self):
        path = filedialog.askopenfilename(filetypes=[("Image files","*.png *.jpg *.jpeg *.bmp")])
        if path:
            self.image_path = path
            img = Image.open(path).convert("L")
            # Resize để hiển thị (giữ tỷ lệ)
            img.thumbnail((350,350))
            self.display_image = ImageTk.PhotoImage(img)
            self.image_label.configure(image=self.display_image, text="")
            self.status_var.set(f"Đã chọn ảnh: {os.path.basename(path)}")

    # ----------- Model load -------------
    def browse_model(self):
        path = filedialog.askopenfilename(filetypes=[("PyTorch checkpoint","*.pth *.pt"), ("All files","*.*")])
        if path:
            self.model_path_var.set(path)

    def load_model(self):
        path = self.model_path_var.get()
        if not os.path.exists(path):
            messagebox.showerror("Lỗi", f"Không tìm thấy file mô hình:\n{path}")
            return

        try:
            checkpoint = torch.load(path, map_location=self.device)
            if 'model_state_dict' in checkpoint and 'class_names' in checkpoint:
                class_names = checkpoint['class_names']
                num_classes = len(class_names)
                model = build_model_with_classes(num_classes)
                model.load_state_dict(checkpoint['model_state_dict'])
                model.to(self.device)
                model.eval()
                self.model = model
                self.class_names = class_names
                self.status_var.set(f"Đã tải mô hình ({num_classes} lớp).")
                messagebox.showinfo("OK", "Tải mô hình thành công.")
            else:
                messagebox.showerror("Lỗi", "File .pth không chứa 'model_state_dict' và 'class_names'.")
        except Exception as e:
            messagebox.showerror("Lỗi khi tải mô hình", str(e))

    # ----------- Image preprocessing -------------
    def preprocess_image(self, path):
        img = Image.open(path).convert("L")
        # Binarize + invert (đưa về nét đen nền trắng)
        img = ImageOps.invert(img)
        img = ImageOps.autocontrast(img)
        # Resize về kích thước đầu vào model
        img = img.resize((IMAGE_SIZE, IMAGE_SIZE))
        arr = np.array(img).astype(np.float32) / 255.0
        arr = (arr - 0.5) / 0.5
        tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
        return tensor

    # ----------- Predict -------------
    def predict(self):
        if self.model is None:
            messagebox.showwarning("Chưa có mô hình", "Vui lòng tải mô hình trước khi dự đoán.")
            return
        if self.image_path is None:
            messagebox.showwarning("Chưa có ảnh", "Vui lòng chọn ảnh ký hiệu trước.")
            return

        tensor = self.preprocess_image(self.image_path).to(self.device)
        with torch.no_grad():
            outputs = self.model(tensor)
            probs = F.softmax(outputs, dim=1).cpu().numpy().squeeze()
            top_idx = probs.argsort()[::-1][:3]
            top_probs = probs[top_idx]
            top_labels = [self.class_names[i] for i in top_idx]

        top1_label = top_labels[0]
        top1_prob = float(top_probs[0])
        self.result_var.set(f"{top1_label} ({top1_prob*100:.1f}%)")

        self.top3_text.delete("1.0", tk.END)
        for i, (lbl, p) in enumerate(zip(top_labels, top_probs), start=1):
            self.top3_text.insert(tk.END, f"{i}. {lbl} — {p*100:.2f}%\n")

        self.status_var.set("Dự đoán xong.")

# ----------- main -------------
def main():
    root = tk.Tk()
    app = MathSymbolImageApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()
