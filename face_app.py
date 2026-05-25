"""
Face Recognition Security System
Run: python face_app.py

Features:
  - Register owner face via webcam
  - Live scan to authenticate (owner vs stranger)
  - Simulates phone-unlock style UI
"""

import os
import sys
import pickle
import time
import threading
import tkinter as tk
from tkinter import messagebox, ttk
from pathlib import Path

import cv2
import numpy as np

try:
    import face_recognition
    FACE_LIB = "face_recognition"
except ImportError:
    FACE_LIB = None

try:
    from PIL import Image, ImageTk
    PIL_OK = True
except ImportError:
    PIL_OK = False


# ─── Colours ────────────────────────────────────────────────────────────────
BG       = "#0d0d1a"
CARD     = "#12122a"
ACCENT   = "#6c63ff"
GREEN    = "#00e676"
RED      = "#ff1744"
YELLOW   = "#ffd600"
WHITE    = "#ffffff"
GREY     = "#8888aa"
BORDER   = "#2a2a4a"

DATA_DIR = Path(__file__).parent / "face_data"
DATA_DIR.mkdir(exist_ok=True)
OWNER_FILE = DATA_DIR / "owner_encodings.pkl"


# ─── Face Engine ─────────────────────────────────────────────────────────────
class FaceEngine:
    """Handles face detection, encoding, and comparison."""

    def __init__(self):
        self.owner_encodings: list = []
        self.load_owner()

    def load_owner(self):
        if OWNER_FILE.exists():
            with open(OWNER_FILE, "rb") as f:
                self.owner_encodings = pickle.load(f)
        else:
            self.owner_encodings = []

    def save_owner(self):
        with open(OWNER_FILE, "wb") as f:
            pickle.dump(self.owner_encodings, f)

    def has_owner(self) -> bool:
        return len(self.owner_encodings) > 0

    def register_face(self, frame_rgb: np.ndarray) -> tuple[bool, str]:
        if FACE_LIB == "face_recognition":
            locs = face_recognition.face_locations(frame_rgb, model="hog")
            if not locs:
                return False, "No face detected. Try again."
            encs = face_recognition.face_encodings(frame_rgb, locs)
            if not encs:
                return False, "Could not encode face. Try again."
            self.owner_encodings.append(encs[0])
            self.save_owner()
            return True, f"Face registered! ({len(self.owner_encodings)} samples)"
        else:
            # Fallback: use OpenCV Haar cascades (stores raw face crop as placeholder)
            return self._register_haar(frame_rgb)

    def _register_haar(self, frame_rgb):
        gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
        faces = _haar_cascade().detectMultiScale(gray, 1.1, 5, minSize=(80, 80))
        if len(faces) == 0:
            return False, "No face detected. Improve lighting and try again."
        # Store a simple mean embedding from the face crop
        x, y, w, h = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)[0]
        crop = cv2.resize(gray[y:y+h, x:x+w], (64, 64)).flatten().astype(float)
        crop /= (np.linalg.norm(crop) + 1e-9)
        self.owner_encodings.append(crop)
        self.save_owner()
        return True, f"Face registered! ({len(self.owner_encodings)} samples)"

    def identify(self, frame_rgb: np.ndarray) -> tuple[str, float, list]:
        """Returns (label, confidence 0-1, face_locations)."""
        if not self.has_owner():
            return "NO_OWNER", 0.0, []

        if FACE_LIB == "face_recognition":
            return self._identify_fr(frame_rgb)
        else:
            return self._identify_haar(frame_rgb)

    def _identify_fr(self, frame_rgb):
        locs = face_recognition.face_locations(frame_rgb, model="hog")
        if not locs:
            return "NO_FACE", 0.0, []
        encs = face_recognition.face_encodings(frame_rgb, locs)
        if not encs:
            return "NO_FACE", 0.0, []

        distances = face_recognition.face_distance(self.owner_encodings, encs[0])
        best = float(np.min(distances))
        confidence = max(0.0, min(1.0, 1 - best))
        label = "OWNER" if best < 0.45 else "STRANGER"
        return label, confidence, locs

    def _identify_haar(self, frame_rgb):
        gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
        faces = _haar_cascade().detectMultiScale(gray, 1.1, 5, minSize=(80, 80))
        if len(faces) == 0:
            return "NO_FACE", 0.0, []

        x, y, w, h = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)[0]
        crop = cv2.resize(gray[y:y+h, x:x+w], (64, 64)).flatten().astype(float)
        crop /= (np.linalg.norm(crop) + 1e-9)

        sims = [float(np.dot(crop, enc)) for enc in self.owner_encodings]
        best_sim = max(sims)
        label = "OWNER" if best_sim > 0.82 else "STRANGER"
        locs_fr = [(y, x+w, y+h, x)]  # top, right, bottom, left
        return label, best_sim, locs_fr


def _haar_cascade():
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    return cv2.CascadeClassifier(cascade_path)


# ─── Main Application ─────────────────────────────────────────────────────────
class FaceRecognitionApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("🔐 Face Recognition Security System")
        self.geometry("980x680")
        self.minsize(860, 600)
        self.configure(bg=BG)
        self.resizable(True, True)

        self.engine = FaceEngine()
        self.cap = None
        self.running = False
        self.mode = "idle"       # idle | register | scan
        self.frame_count = 0
        self.register_samples = 0
        self.unlock_result = None
        self.result_display_until = 0

        if not PIL_OK:
            messagebox.showerror("Missing library",
                                 "Please install Pillow: pip install Pillow")
            sys.exit(1)

        self._build_ui()
        self._update_status_bar()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ── UI Build ──────────────────────────────────────────────────────────────
    def _build_ui(self):
        # Header
        hdr = tk.Frame(self, bg=ACCENT, height=60)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)
        tk.Label(hdr, text="🔐  Face Recognition Security System",
                 font=("Segoe UI", 17, "bold"), bg=ACCENT, fg=WHITE
                 ).pack(side="left", padx=20, pady=12)
        self.lib_label = tk.Label(hdr,
                                  text=f"Engine: {FACE_LIB or 'OpenCV-Haar (fallback)'}",
                                  font=("Segoe UI", 9), bg=ACCENT, fg="#c9c6ff")
        self.lib_label.pack(side="right", padx=16)

        # Body
        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True, padx=12, pady=12)
        body.columnconfigure(0, weight=5)
        body.columnconfigure(1, weight=3)
        body.rowconfigure(0, weight=1)

        self._build_camera_panel(body)
        self._build_control_panel(body)

        # Status bar
        self.status_var = tk.StringVar(value="Ready.")
        tk.Label(self, textvariable=self.status_var,
                 font=("Segoe UI", 9), bg="#07070f", fg=GREY,
                 anchor="w", padx=10
                 ).pack(fill="x", side="bottom")

    def _build_camera_panel(self, parent):
        frame = tk.Frame(parent, bg=CARD, highlightthickness=1,
                         highlightbackground=BORDER)
        frame.grid(row=0, column=0, sticky="nsew", padx=(0, 8))

        tk.Label(frame, text="📷 Live Camera Feed",
                 font=("Segoe UI", 12, "bold"), bg=CARD, fg=WHITE
                 ).pack(anchor="w", padx=14, pady=(12, 4))

        self.cam_label = tk.Label(frame, bg="#000010",
                                  text="Camera feed will appear here\nwhen scanning starts.",
                                  fg=GREY, font=("Segoe UI", 12))
        self.cam_label.pack(fill="both", expand=True, padx=14, pady=(0, 10))

        # Result overlay label
        self.result_label = tk.Label(frame, text="", font=("Segoe UI", 26, "bold"),
                                     bg=CARD, fg=WHITE)
        self.result_label.pack(pady=(0, 10))

    def _build_control_panel(self, parent):
        frame = tk.Frame(parent, bg=CARD, highlightthickness=1,
                         highlightbackground=BORDER)
        frame.grid(row=0, column=1, sticky="nsew")

        # Phone mock
        phone = tk.Frame(frame, bg="#1a1a2e", highlightthickness=2,
                         highlightbackground=ACCENT)
        phone.pack(fill="x", padx=16, pady=(14, 10))

        self.lock_icon = tk.Label(phone, text="🔒", font=("Segoe UI", 48),
                                  bg="#1a1a2e", fg=WHITE)
        self.lock_icon.pack(pady=(16, 4))
        self.lock_text = tk.Label(phone, text="LOCKED",
                                  font=("Segoe UI", 14, "bold"),
                                  bg="#1a1a2e", fg=YELLOW)
        self.lock_text.pack(pady=(0, 6))
        self.lock_sub = tk.Label(phone, text="Scan your face to unlock",
                                 font=("Segoe UI", 9), bg="#1a1a2e", fg=GREY)
        self.lock_sub.pack(pady=(0, 16))

        # Owner status
        self.owner_status = tk.Label(frame, text="", font=("Segoe UI", 10),
                                     bg=CARD, fg=GREY)
        self.owner_status.pack(pady=4)
        self._refresh_owner_status()

        # Buttons
        btn_cfg = dict(font=("Segoe UI", 11, "bold"), relief="flat",
                       bd=0, cursor="hand2", pady=10)

        self._cbtn(frame, "👤 Register Owner Face", self._start_register,
                   ACCENT, **btn_cfg).pack(fill="x", padx=16, pady=4)

        self._cbtn(frame, "🔍 Start Face Scan", self._start_scan,
                   "#00897b", **btn_cfg).pack(fill="x", padx=16, pady=4)

        self._cbtn(frame, "⏹ Stop Camera", self._stop_camera,
                   "#37474f", **btn_cfg).pack(fill="x", padx=16, pady=4)

        self._cbtn(frame, "🗑 Clear Owner Data", self._clear_owner,
                   "#b71c1c", **btn_cfg).pack(fill="x", padx=16, pady=4)

        # Info box
        info = tk.Frame(frame, bg="#0d1b2a")
        info.pack(fill="x", padx=16, pady=(14, 14))
        tk.Label(info, text="ℹ️ How to use",
                 font=("Segoe UI", 10, "bold"), bg="#0d1b2a", fg=WHITE
                 ).pack(anchor="w", padx=10, pady=(8, 2))
        steps = (
            "1. Click Register Owner Face\n"
            "2. Look at the camera — 5 samples\n   are captured automatically\n"
            "3. Click Start Face Scan\n"
            "4. 🟢 Owner → Phone Unlocks\n"
            "   🔴 Stranger → Access Denied"
        )
        tk.Label(info, text=steps, font=("Segoe UI", 9),
                 bg="#0d1b2a", fg=GREY, justify="left"
                 ).pack(anchor="w", padx=10, pady=(0, 10))

    # ── Actions ───────────────────────────────────────────────────────────────
    def _start_register(self):
        ans = messagebox.askyesno(
            "Register Owner",
            "This will add your face as the device owner.\n"
            "You can run registration multiple times to add samples.\n\nContinue?")
        if not ans:
            return
        self.register_samples = 0
        self.mode = "register"
        self.result_label.config(text="")
        self._open_camera()

    def _start_scan(self):
        if not self.engine.has_owner():
            messagebox.showwarning("No owner",
                                   "Register the owner face first!")
            return
        self.mode = "scan"
        self.result_label.config(text="")
        self._set_locked()
        self._open_camera()

    def _stop_camera(self):
        self.mode = "idle"
        self.running = False
        if self.cap:
            self.cap.release()
            self.cap = None
        self.cam_label.config(image="",
                              text="Camera stopped.\nPress a button to begin.",
                              fg=GREY)
        self.result_label.config(text="")
        self.status_var.set("Camera stopped.")

    def _clear_owner(self):
        if not messagebox.askyesno("Clear data",
                                   "Delete all owner face data?"):
            return
        self.engine.owner_encodings = []
        if OWNER_FILE.exists():
            OWNER_FILE.unlink()
        self._refresh_owner_status()
        self._set_locked()
        messagebox.showinfo("Done", "Owner data cleared.")

    # ── Camera Loop ───────────────────────────────────────────────────────────
    def _open_camera(self):
        if self.running:
            return  # already open
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Camera Error",
                                 "Cannot open webcam. Make sure it's connected.")
            self.cap = None
            return
        self.running = True
        threading.Thread(target=self._camera_loop, daemon=True).start()

    def _camera_loop(self):
        register_interval = 0   # frame counter for registration

        while self.running and self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.05)
                continue

            frame = cv2.flip(frame, 1)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            if self.mode == "register":
                register_interval += 1
                frame_rgb, status = self._do_register(
                    frame_rgb, register_interval)

            elif self.mode == "scan":
                frame_rgb = self._do_scan(frame_rgb)

            # Show frame
            img = Image.fromarray(frame_rgb)
            w = self.cam_label.winfo_width() or 560
            h = self.cam_label.winfo_height() or 420
            img = img.resize((w, h), Image.LANCZOS)
            imgtk = ImageTk.PhotoImage(image=img)
            self.cam_label.configure(image=imgtk, text="")
            self.cam_label.image = imgtk

            time.sleep(0.03)

        self.running = False

    def _do_register(self, frame_rgb, interval):
        if self.register_samples >= 5:
            self.mode = "idle"
            self.running = False
            self.after(0, lambda: messagebox.showinfo(
                "Done", f"✅ Owner registered with {self.register_samples} samples!\n"
                        "You can now start Face Scan."))
            self.after(0, self._refresh_owner_status)
            return frame_rgb, ""

        # Draw box
        frame_rgb = self._draw_guide(frame_rgb, "REGISTERING — Hold still", YELLOW)

        if interval % 20 == 0:  # capture every ~20 frames
            ok, msg = self.engine.register_face(frame_rgb)
            if ok:
                self.register_samples += 1
                self.after(0, lambda m=msg: self.status_var.set(m))
        return frame_rgb, ""

    def _do_scan(self, frame_rgb):
        label, confidence, locs = self.engine.identify(frame_rgb)

        now = time.time()
        if label == "OWNER":
            color = (0, 230, 118)  # green
            self.after(0, lambda: self._set_unlocked())
            frame_rgb = self._draw_boxes(frame_rgb, locs, color,
                                         f"OWNER  {confidence*100:.0f}%")
        elif label == "STRANGER":
            color = (255, 23, 68)  # red
            self.after(0, lambda: self._set_denied())
            frame_rgb = self._draw_boxes(frame_rgb, locs, color,
                                         f"STRANGER  — ACCESS DENIED")
        else:
            frame_rgb = self._draw_guide(frame_rgb,
                                         "Scanning… look at camera", GREY)

        return frame_rgb

    # ── Drawing helpers ───────────────────────────────────────────────────────
    @staticmethod
    def _draw_boxes(frame, locs, color, label):
        for (top, right, bottom, left) in locs:
            cv2.rectangle(frame, (left, top), (right, bottom), color, 3)
            cv2.rectangle(frame, (left, bottom - 30), (right, bottom),
                          color, cv2.FILLED)
            cv2.putText(frame, label, (left + 4, bottom - 8),
                        cv2.FONT_HERSHEY_DUPLEX, 0.55, (255, 255, 255), 1)
        return frame

    @staticmethod
    def _draw_guide(frame, text, color_tuple):
        h, w = frame.shape[:2]
        if isinstance(color_tuple, str):
            # hex → tuple
            c = color_tuple.lstrip("#")
            color_tuple = tuple(int(c[i:i+2], 16) for i in (0, 2, 4))
        cx, cy = w // 2, h // 2
        cv2.ellipse(frame, (cx, cy), (120, 150), 0, 0, 360,
                    color_tuple[::-1], 3)  # BGR
        cv2.putText(frame, text, (20, h - 16),
                    cv2.FONT_HERSHEY_DUPLEX, 0.55,
                    color_tuple[::-1], 1)
        return frame

    # ── Lock screen helpers ───────────────────────────────────────────────────
    def _set_locked(self):
        self.lock_icon.config(text="🔒", fg=WHITE)
        self.lock_text.config(text="LOCKED", fg=YELLOW)
        self.lock_sub.config(text="Scan your face to unlock")
        self.result_label.config(text="")

    def _set_unlocked(self):
        self.lock_icon.config(text="🔓", fg=GREEN)
        self.lock_text.config(text="UNLOCKED", fg=GREEN)
        self.lock_sub.config(text="Welcome, Owner! 👋")
        self.result_label.config(text="✅ OWNER VERIFIED", fg=GREEN)

    def _set_denied(self):
        self.lock_icon.config(text="🚫", fg=RED)
        self.lock_text.config(text="ACCESS DENIED", fg=RED)
        self.lock_sub.config(text="Not the owner. Try again.")
        self.result_label.config(text="❌ STRANGER DETECTED", fg=RED)

    def _refresh_owner_status(self):
        n = len(self.engine.owner_encodings)
        if n:
            self.owner_status.config(
                text=f"✅ Owner registered ({n} sample{'s' if n!=1 else ''})",
                fg=GREEN)
        else:
            self.owner_status.config(
                text="❌ No owner registered", fg=RED)

    def _update_status_bar(self):
        if self.running:
            self.status_var.set(f"Mode: {self.mode.upper()} | Camera active")
        self.after(800, self._update_status_bar)

    def _on_close(self):
        self.running = False
        if self.cap:
            self.cap.release()
        self.destroy()

    # ── Widget helper ─────────────────────────────────────────────────────────
    @staticmethod
    def _cbtn(parent, text, cmd, bg, **kw):
        return tk.Button(parent, text=text, command=cmd,
                         bg=bg, fg=WHITE, activebackground=bg,
                         activeforeground=WHITE, **kw)


if __name__ == "__main__":
    app = FaceRecognitionApp()
    app.mainloop()
