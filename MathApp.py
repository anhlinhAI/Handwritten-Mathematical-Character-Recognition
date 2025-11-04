"""
math_symbol_tkinter_app.py
Ứng dụng Tkinter đơn giản để vẽ ký hiệu toán học và nhận dạng bằng mô hình PyTorch.
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageDraw, ImageOps
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
import numpy as np
import os

# ----------- Cấu hình mặc định -------------
DEFAULT_MODEL_PATH = "math_symbol_model.pth"  # đổi nếu cần
CANVAS_SIZE = 280   # pixel (vuông). Dùng tỉ lệ 280x280 sau resize xuống 64x64
DRAW_WIDTH = 18     # độ dày nét vẽ
# -------------------------------------------

# ----------- Kiến trúc mô hình (phù hợp với mô hình đã train) -------------
class MathSymbolCNN(nn.Module):
    def __init__(self, num_classes):
        super(MathSymbolCNN, self).__init__()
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
            nn.Linear(256, 10)  # placeholder, sẽ replace sau khi load checkpoint
        )

    def forward(self, x):
        return self.model(x)

# helper để tạo model đúng kích thước output sau khi biết num_classes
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
class MathRecognizerApp:
    def __init__(self, root):
        self.root = root
        root.title("Math Symbol Recognizer")
        root.geometry("760x420")
        root.resizable(False, False)

        # left: canvas vẽ
        self.canvas_frame = ttk.Frame(root)
        self.canvas_frame.place(x=10, y=10, width=420, height=400)

        label = ttk.Label(self.canvas_frame, text="Vẽ ký hiệu ở đây", font=("Segoe UI", 12))
        label.pack(pady=(6,0))

        self.canvas = tk.Canvas(self.canvas_frame, bg="white", width=CANVAS_SIZE, height=CANVAS_SIZE, highlightthickness=2, highlightbackground="#ddd")
        self.canvas.pack(padx=10, pady=10)
        self.canvas.bind("<B1-Motion>", self.paint)
        self.canvas.bind("<Button-1>", self.start_pos)

        # internal image (PIL) để vẽ thực tế (đỡ phải screenshot)
        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=255)  # 'L' grayscale, white background
        self.draw = ImageDraw.Draw(self.image)

        # Controls
        self.controls_frame = ttk.Frame(root)
        self.controls_frame.place(x=440, y=10, width=310, height=400)

        # Model load
        self.model_path_var = tk.StringVar(value=DEFAULT_MODEL_PATH)
        ttk.Label(self.controls_frame, text="Model file (.pth):").pack(anchor="w", padx=8, pady=(8,0))
        entry_frame = ttk.Frame(self.controls_frame)
        entry_frame.pack(fill="x", padx=8)
        self.model_entry = ttk.Entry(entry_frame, textvariable=self.model_path_var, width=30)
        self.model_entry.pack(side="left", fill="x", expand=True)
        ttk.Button(entry_frame, text="Chọn...", command=self.browse_model).pack(side="left", padx=6)

        ttk.Button(self.controls_frame, text="Tải mô hình", command=self.load_model).pack(padx=8, pady=(10,6), fill="x")

        # Action buttons
        btns = ttk.Frame(self.controls_frame)
        btns.pack(fill="x", padx=8, pady=(6,6))
        ttk.Button(btns, text="Dự đoán (Predict)", command=self.predict).pack(side="left", expand=True, fill="x", padx=(0,6))
        ttk.Button(btns, text="Xóa (Clear)", command=self.clear).pack(side="left", expand=True, fill="x")

        ttk.Button(self.controls_frame, text="Lưu ảnh vẽ...", command=self.save_image).pack(padx=8, pady=(6,6), fill="x")

        # Output display
        ttk.Label(self.controls_frame, text="Kết quả nhận dạng:", font=("Segoe UI", 11, "bold")).pack(anchor="w", padx=8, pady=(10,0))
        self.result_var = tk.StringVar(value="—")
        self.result_label = ttk.Label(self.controls_frame, textvariable=self.result_var, font=("Segoe UI", 22), foreground="#1a73e8")
        self.result_label.pack(anchor="w", padx=8, pady=(6,4))

        ttk.Label(self.controls_frame, text="Top 3 dự đoán:").pack(anchor="w", padx=8, pady=(6,0))
        self.top3_text = tk.Text(self.controls_frame, height=6, width=35)
        self.top3_text.pack(padx=8, pady=(4,6))

        # status
        self.status_var = tk.StringVar(value="Mô hình chưa được tải.")
        ttk.Label(self.controls_frame, textvariable=self.status_var, foreground="#666").pack(anchor="w", padx=8, pady=(6,0))

        # variables for drawing
        self.last_x, self.last_y = None, None

        # model placeholders
        self.model = None
        self.class_names = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # set some styling
        style = ttk.Style()
        style.theme_use('clam')

    # ---------- drawing handlers ----------
    def start_pos(self, event):
        self.last_x, self.last_y = event.x, event.y
        # draw a dot (in case of click without move)
        self.canvas.create_oval(event.x, event.y, event.x+1, event.y+1, fill="black", outline="black")
        self.draw.ellipse([event.x - DRAW_WIDTH//2, event.y - DRAW_WIDTH//2,
                           event.x + DRAW_WIDTH//2, event.y + DRAW_WIDTH//2], fill=0)

    def paint(self, event):
        x, y = event.x, event.y
        if self.last_x is not None and self.last_y is not None:
            # draw on tkinter canvas
            self.canvas.create_line(self.last_x, self.last_y, x, y, width=DRAW_WIDTH, fill="black", capstyle=tk.ROUND, smooth=True)
            # draw on PIL image (so we have image to feed model)
            self.draw.line([self.last_x, self.last_y, x, y], fill=0, width=DRAW_WIDTH)
        self.last_x, self.last_y = x, y

    # ---------- control handlers ----------
    def clear(self):
        self.canvas.delete("all")
        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=255)
        self.draw = ImageDraw.Draw(self.image)
        self.result_var.set("—")
        self.top3_text.delete("1.0", tk.END)
        self.status_var.set("Canvas đã được xóa.")
        self.last_x, self.last_y = None, None

    def save_image(self):
        path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG Image","*.png")])
        if path:
            # invert so strokes are black on white (already black on white) — but save a copy scaled to 280
            img = self.image.copy()
            img.save(path)
            self.status_var.set(f"Đã lưu ảnh: {os.path.basename(path)}")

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
            # checkpoint expected to have: 'model_state_dict' and 'class_names'
            if 'model_state_dict' in checkpoint and 'class_names' in checkpoint:
                class_names = checkpoint['class_names']
                num_classes = len(class_names)
                model = build_model_with_classes(num_classes)
                model.load_state_dict(checkpoint['model_state_dict'])
                model.to(self.device)
                model.eval()
                self.model = model
                self.class_names = class_names
                self.status_var.set(f"Đã tải mô hình: {os.path.basename(path)} ({num_classes} lớp)")
                messagebox.showinfo("OK", "Tải mô hình thành công.")
            else:
                # Maybe user saved raw state_dict without wrapper
                # Try to infer class_names field or prompt user
                messagebox.showerror("Lỗi", "File .pth không chứa 'model_state_dict' và 'class_names'. Xin kiểm tra.")
        except Exception as e:
            messagebox.showerror("Lỗi khi tải mô hình", str(e))

    # ---------- preprocessing & predict ----------
    def preprocess_image(self, pil_img):
        """
        Input: PIL grayscale image (L) with white background and black strokes.
        Steps: resize to 64x64, normalize to [-1,1] as during training (mean=0.5,std=0.5)
        Return: torch tensor shape (1,1,64,64)
        """
        # Ensure white background + center crop/pad if needed
        img = pil_img.copy()
        # Optional: invert if background is black (we assume white bg & black strokes)
        if img.mode != "L":
            img = img.convert("L")
        # Resize to 64x64 (model trained with Resize((64,64)))
        img = img.resize((64, 64), Image.Resampling.LANCZOS)
        arr = np.array(img).astype(np.float32) / 255.0  # 0..1
        # normalize using mean=0.5 std=0.5 => (x - 0.5)/0.5 -> range [-1,1]
        arr = (arr - 0.5) / 0.5
        tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)  # (1,1,64,64)
        return tensor

    def predict(self):
        if self.model is None:
            messagebox.showwarning("Chưa có mô hình", "Vui lòng tải mô hình (.pth) trước khi dự đoán.")
            return
        # Use internal PIL image
        pil_img = self.image
        # optional: trim whitespace to center symbol (simple bbox crop)
        bbox = ImageOps.invert(pil_img).getbbox()
        if bbox:
            cropped = pil_img.crop(bbox)
            # pad to square
            max_side = max(cropped.size)
            padded = Image.new("L", (max_side, max_side), color=255)
            padded.paste(cropped, ((max_side - cropped.size[0])//2, (max_side - cropped.size[1])//2))
            proc_img = padded
        else:
            proc_img = pil_img

        tensor = self.preprocess_image(proc_img).to(self.device)

        with torch.no_grad():
            outputs = self.model(tensor)
            probs = F.softmax(outputs, dim=1).cpu().numpy().squeeze()
            top_idx = probs.argsort()[::-1][:3]
            top_probs = probs[top_idx]
            top_labels = [self.class_names[i] for i in top_idx]

        # show top1
        top1_label = top_labels[0]
        top1_prob = float(top_probs[0])
        self.result_var.set(f"{top1_label}  ({top1_prob*100:.1f}%)")

        # show top3
        self.top3_text.delete("1.0", tk.END)
        for i, (lbl, p) in enumerate(zip(top_labels, top_probs), start=1):
            self.top3_text.insert(tk.END, f"{i}. {lbl} — {p*100:.2f}%\n")

        self.status_var.set("Dự đoán xong.")

# ---------- main ----------
def main():
    root = tk.Tk()
    app = MathRecognizerApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()
