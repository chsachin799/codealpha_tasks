import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import threading
import cv2
import queue
import time
import colorsys
import os
import sys
from PIL import Image, ImageTk

# Try imports
try:
    import torch
    import torchvision
    from torchvision.models.detection import ssdlite320_mobilenet_v3_large, SSDLite320_MobileNet_V3_Large_Weights
    import torchvision.transforms.functional as F
except ImportError as e:
    messagebox.showerror(
        "Dependency Error",
        f"Missing package: {e.name}\nPlease install dependencies: pip install torch torchvision opencv-python pillow"
    )

# COCO Class Mapping (SSDLite uses the standard 91 coco classes)
COCO_CLASSES = [
    '__background__', 'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus',
    'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'street sign', 'stop sign',
    'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant',
    'bear', 'zebra', 'giraffe', 'hat', 'backpack', 'umbrella', 'shoe', 'eye glasses',
    'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 'kite',
    'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket', 'bottle',
    'plate', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
    'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake',
    'chair', 'couch', 'potted plant', 'bed', 'mirror', 'dining table', 'window', 'desk',
    'toilet', 'door', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone',
    'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'blender', 'book', 'clock',
    'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
]

# Trackable categories for UI selection
POPULAR_CATEGORIES = ['person', 'car', 'dog', 'cat', 'bicycle', 'motorcycle', 'backpack', 'cell phone', 'laptop', 'bottle']

def calculate_iou(box1, box2):
    # Format: [xmin, ymin, xmax, ymax]
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    
    union = area1 + area2 - intersection
    if union <= 0:
        return 0.0
    return intersection / union

class IoUTracker:
    def __init__(self, max_lost=10, iou_threshold=0.3):
        self.tracks = {}  # id -> { "box": [...], "label": int, "lost": int, "trail": [...] }
        self.next_id = 1
        self.max_lost = max_lost
        self.iou_threshold = iou_threshold
        
    def update(self, detected_boxes, detected_labels):
        updated_tracks = {}
        matched_detections = set()
        
        # Match existing tracks
        for track_id, track in self.tracks.items():
            best_iou = -1
            best_det_idx = -1
            
            for i, det_box in enumerate(detected_boxes):
                if i in matched_detections:
                    continue
                if detected_labels[i] != track["label"]:
                    continue
                
                iou = calculate_iou(track["box"], det_box)
                if iou > best_iou:
                    best_iou = iou
                    best_det_idx = i
                    
            if best_iou >= self.iou_threshold and best_det_idx != -1:
                matched_detections.add(best_det_idx)
                box = detected_boxes[best_det_idx]
                
                # Update trail
                trail = list(track["trail"])
                center = (int((box[0] + box[2])/2), int((box[1] + box[3])/2))
                trail.append(center)
                if len(trail) > 15:
                    trail.pop(0)
                    
                updated_tracks[track_id] = {
                    "box": box,
                    "label": track["label"],
                    "lost": 0,
                    "trail": trail
                }
            else:
                # Keep active tracks for max_lost frames
                lost_count = track["lost"] + 1
                if lost_count <= self.max_lost:
                    updated_tracks[track_id] = {
                        "box": track["box"],
                        "label": track["label"],
                        "lost": lost_count,
                        "trail": track["trail"]
                    }
                    
        # Spawn new tracks
        for i, det_box in enumerate(detected_boxes):
            if i not in matched_detections:
                center = (int((det_box[0] + det_box[2])/2), int((det_box[1] + det_box[3])/2))
                updated_tracks[self.next_id] = {
                    "box": det_box,
                    "label": detected_labels[i],
                    "lost": 0,
                    "trail": [center]
                }
                self.next_id += 1
                
        self.tracks = updated_tracks
        return self.tracks

class ObjectDetectorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Real-Time Object Detector & Tracker")
        self.root.geometry("1100x650")
        self.root.configure(bg="#1e222b")
        self.root.minsize(900, 500)
        
        # State variables
        self.is_running = False
        self.cap = None
        self.video_source = "webcam" # "webcam" or "file"
        self.video_file_path = ""
        self.frame_queue = queue.Queue(maxsize=2)
        
        # Model loading state
        self.model_loaded = False
        
        self.create_widgets()
        
        # Load Model asynchronously so GUI doesn't hang
        self.log("Loading SSDLite pre-trained detection model...")
        threading.Thread(target=self.load_model, daemon=True).start()
        
    def create_widgets(self):
        # Header
        header = tk.Frame(self.root, bg="#21252b", pady=15)
        header.pack(fill=tk.X)
        tk.Label(
            header, 
            text="🔍 OBJECT DETECTION AND TRACKING (SSDLite + IoU Tracker)", 
            font=("Segoe UI", 14, "bold"), 
            fg="#528bff", 
            bg="#21252b"
        )
        header.pack()
        
        # Main Layout
        main_frame = tk.Frame(self.root, bg="#1e222b", padx=15, pady=10)
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Left Panel (Dashboard Controls)
        left_panel = tk.LabelFrame(
            main_frame, 
            text=" Control Center ", 
            bg="#1e222b", 
            fg="#abb2bf", 
            font=("Segoe UI", 10, "bold"),
            padx=15, 
            pady=10,
            bd=1,
            relief=tk.FLAT,
            highlightthickness=1,
            highlightbackground="#3e4451"
        )
        left_panel.place(relx=0.0, rely=0.0, relwidth=0.32, relheight=1.0)
        
        # Source Selection
        tk.Label(left_panel, text="Video Source:", fg="#abb2bf", bg="#1e222b", font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(5, 2))
        
        self.source_var = tk.StringVar(value="webcam")
        src_webcam = tk.Radiobutton(
            left_panel, 
            text="Webcam (Default)", 
            variable=self.source_var, 
            value="webcam", 
            bg="#1e222b", 
            fg="#ffffff", 
            selectcolor="#1e222b",
            activebackground="#1e222b",
            activeforeground="#ffffff",
            command=self.on_source_change
        )
        src_webcam.pack(anchor="w")
        
        src_file = tk.Radiobutton(
            left_panel, 
            text="Local Video File", 
            variable=self.source_var, 
            value="file", 
            bg="#1e222b", 
            fg="#ffffff", 
            selectcolor="#1e222b",
            activebackground="#1e222b",
            activeforeground="#ffffff",
            command=self.on_source_change
        )
        src_file.pack(anchor="w")
        
        # File path select button (starts disabled)
        self.file_btn = tk.Button(
            left_panel, 
            text="Select Video File", 
            bg="#2c313c", 
            fg="#abb2bf", 
            activebackground="#3e4451", 
            activeforeground="#ffffff", 
            bd=0, 
            cursor="hand2", 
            command=self.select_video_file,
            pady=5,
            state=tk.DISABLED
        )
        self.file_btn.pack(fill=tk.X, pady=(5, 10))
        
        # Confidence slider
        tk.Label(left_panel, text="Confidence Threshold:", fg="#abb2bf", bg="#1e222b", font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(10, 2))
        self.conf_var = tk.DoubleVar(value=0.45)
        self.conf_slider = tk.Scale(
            left_panel, 
            from_=0.15, 
            to=0.95, 
            resolution=0.05,
            orient=tk.HORIZONTAL, 
            variable=self.conf_var, 
            bg="#1e222b", 
            fg="#ffffff", 
            troughcolor="#282c34", 
            highlightthickness=0,
            bd=0
        )
        self.conf_slider.pack(fill=tk.X, pady=(0, 10))
        
        # Active Checkboxes for Detection Classes
        tk.Label(left_panel, text="Target Classes to Detect:", fg="#abb2bf", bg="#1e222b", font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(5, 5))
        
        # Scrollable container for checkboxes
        checkbox_outer = tk.Frame(left_panel, bg="#282c34", bd=0, highlightthickness=1, highlightbackground="#3e4451")
        checkbox_outer.pack(fill=tk.X, expand=False, pady=5)
        
        canvas_cb = tk.Canvas(checkbox_outer, bg="#282c34", bd=0, highlightthickness=0, height=130)
        scroll_cb = ttk.Scrollbar(checkbox_outer, orient="vertical", command=canvas_cb.yview)
        scroll_frame_cb = tk.Frame(canvas_cb, bg="#282c34")
        
        scroll_frame_cb.bind(
            "<Configure>",
            lambda e: canvas_cb.configure(scrollregion=canvas_cb.bbox("all"))
        )
        canvas_cb.create_window((0, 0), window=scroll_frame_cb, anchor="nw")
        canvas_cb.configure(yscrollcommand=scroll_cb.set)
        
        canvas_cb.pack(side="left", fill="both", expand=True)
        scroll_cb.pack(side="right", fill="y")
        
        # Build Checkboxes
        self.class_vars = {}
        for c in POPULAR_CATEGORIES:
            var = tk.BooleanVar(value=True if c in ['person', 'car', 'dog'] else False)
            self.class_vars[c] = var
            cb = tk.Checkbutton(
                scroll_frame_cb, 
                text=c.capitalize(), 
                variable=var, 
                bg="#282c34", 
                fg="#ffffff",
                selectcolor="#282c34",
                activebackground="#282c34",
                activeforeground="#ffffff",
                pady=2
            )
            cb.pack(anchor="w", padx=10)
            
        # Start/Stop Actions
        self.start_btn = tk.Button(
            left_panel, 
            text="Start Capture & Track", 
            bg="#2c313c", 
            fg="#abb2bf", 
            activebackground="#3e4451", 
            activeforeground="#ffffff", 
            bd=0, 
            cursor="hand2", 
            command=self.toggle_processing,
            font=("Segoe UI", 10, "bold"),
            pady=8,
            state=tk.DISABLED
        )
        self.start_btn.pack(fill=tk.X, pady=(15, 5))
        
        # Console Log
        tk.Label(left_panel, text="System Log:", fg="#abb2bf", bg="#1e222b", font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(10, 2))
        self.log_box = tk.Text(
            left_panel, 
            bg="#282c34", 
            fg="#61afef", 
            bd=0, 
            font=("Consolas", 9),
            height=5,
            padx=5,
            pady=5
        )
        self.log_box.pack(fill=tk.X)
        self.log_box.config(state=tk.DISABLED)
        
        # Right Panel (Video Window)
        right_panel = tk.Frame(main_frame, bg="#1c1f24")
        right_panel.place(relx=0.34, rely=0.0, relwidth=0.66, relheight=1.0)
        
        # Dashboard parameters overlay frame
        stats_frame = tk.Frame(right_panel, bg="#21252b", padx=15, pady=8)
        stats_frame.pack(fill=tk.X)
        
        self.fps_lbl = tk.Label(stats_frame, text="FPS: 0.0", fg="#98c379", bg="#21252b", font=("Segoe UI", 10, "bold"))
        self.fps_lbl.pack(side=tk.LEFT, padx=(0, 25))
        
        self.objects_lbl = tk.Label(stats_frame, text="Tracking: 0 objects", fg="#e5c07b", bg="#21252b", font=("Segoe UI", 10, "bold"))
        self.objects_lbl.pack(side=tk.LEFT)
        
        # Video Viewer Screen
        self.video_canvas = tk.Label(right_panel, bg="#1e222b")
        self.video_canvas.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        self.show_placeholder()
        
    def log(self, text):
        self.log_box.config(state=tk.NORMAL)
        self.log_box.insert(tk.END, text + "\n")
        self.log_box.see(tk.END)
        self.log_box.config(state=tk.DISABLED)
        
    def show_placeholder(self):
        # Create dark background image for canvas placeholder
        img = Image.new("RGB", (640, 480), "#1e222b")
        photo = ImageTk.PhotoImage(img)
        self.video_canvas.config(image=photo)
        self.video_canvas.image = photo
        
    def load_model(self):
        try:
            weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
            self.model = ssdlite320_mobilenet_v3_large(weights=weights)
            self.model.eval()
            self.model_loaded = True
            
            # Update UI on main thread
            self.root.after(0, self.on_model_loaded)
        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("Model Error", f"Failed to load detection model: {e}"))
            
    def on_model_loaded(self):
        self.log("✓ SSDLite detection model loaded successfully.")
        self.start_btn.config(state=tk.NORMAL, bg="#528bff", fg="#ffffff")
        
    def on_source_change(self):
        src = self.source_var.get()
        if src == "file":
            self.file_btn.config(state=tk.NORMAL, bg="#3e4451", fg="#ffffff")
        else:
            self.file_btn.config(state=tk.DISABLED, bg="#2c313c", fg="#abb2bf")
            
    def select_video_file(self):
        path = filedialog.askopenfilename(
            title="Select Video File",
            filetypes=[("Video Files", "*.mp4 *.avi *.mkv *.mov")]
        )
        if path:
            self.video_file_path = path
            self.log(f"Selected video: {os.path.basename(path)}")
            self.file_btn.config(text=f"File: {os.path.basename(path)[:15]}...")
            
    def toggle_processing(self):
        if self.is_running:
            self.stop_processing()
        else:
            self.start_processing()
            
    def start_processing(self):
        # Configure input source
        src = self.source_var.get()
        if src == "webcam":
            self.cap = cv2.VideoCapture(0)
            self.log("Initializing Webcam feed...")
        else:
            if not self.video_file_path or not os.path.exists(self.video_file_path):
                messagebox.showwarning("Warning", "Please select a valid local video file.")
                return
            self.cap = cv2.VideoCapture(self.video_file_path)
            self.log(f"Initializing Video file: {os.path.basename(self.video_file_path)}")
            
        if not self.cap.isOpened():
            messagebox.showerror("Error", "Could not open video capture device/file.")
            return
            
        self.is_running = True
        self.start_btn.config(text="Stop Capture & Track", bg="#e06c75")
        
        # Clear queue
        while not self.frame_queue.empty():
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                break
                
        # Start background loop thread
        threading.Thread(target=self.video_processing_loop, daemon=True).start()
        
        # Start GUI polling
        self.root.after(20, self.update_gui_frame)
        
    def stop_processing(self):
        self.is_running = False
        self.start_btn.config(text="Start Capture & Track", bg="#528bff")
        
        if self.cap:
            self.cap.release()
            self.cap = None
            
        self.show_placeholder()
        self.fps_lbl.config(text="FPS: 0.0")
        self.objects_lbl.config(text="Tracking: 0 objects")
        self.log("Capture and tracking stopped.")
        
    def get_track_color(self, track_id):
        # Generate stable, contrasting colors based on tracking ID
        hue = (track_id * 77) % 360 / 360.0
        r, g, b = colorsys.hsv_to_rgb(hue, 0.8, 0.9)
        return int(r*255), int(g*255), int(b*255)
        
    def video_processing_loop(self):
        tracker = IoUTracker(max_lost=12, iou_threshold=0.25)
        prev_time = time.time()
        
        while self.is_running:
            ret, frame = self.cap.read()
            if not ret:
                # If reading video file, loop back or stop
                if self.source_var.get() == "file":
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0) # loop
                    continue
                else:
                    self.log("Failed to capture frame from webcam.")
                    break
                    
            # Compute real FPS
            curr_time = time.time()
            fps = 1.0 / max(0.001, curr_time - prev_time)
            prev_time = curr_time
            
            # Resize frame to standard size (improves inference speed dramatically)
            h, w = frame.shape[:2]
            scale = 480.0 / w
            frame_resized = cv2.resize(frame, (480, int(h * scale)))
            rh, rw = frame_resized.shape[:2]
            
            # Run detection
            rgb_resized = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
            img_tensor = F.to_tensor(rgb_resized)
            
            # Get settings
            conf_thresh = self.conf_var.get()
            
            # Fetch active target categories
            active_classes = [c for c, var in self.class_vars.items() if var.get()]
            
            # Model prediction
            with torch.no_grad():
                predictions = self.model([img_tensor])
                
            prediction = predictions[0]
            boxes = prediction['boxes'].cpu().numpy()
            labels = prediction['labels'].cpu().numpy()
            scores = prediction['scores'].cpu().numpy()
            
            # Filter boxes by category + confidence
            detected_boxes = []
            detected_labels = []
            
            for i in range(len(scores)):
                if scores[i] < conf_thresh:
                    continue
                    
                label_idx = labels[i]
                if label_idx < len(COCO_CLASSES):
                    class_name = COCO_CLASSES[label_idx]
                    if class_name in active_classes:
                        detected_boxes.append(boxes[i])
                        detected_labels.append(class_name)
                        
            # Update Tracker
            tracks = tracker.update(detected_boxes, detected_labels)
            
            # Draw tracking visualization on frame
            for track_id, track in tracks.items():
                if track["lost"] > 0:
                    continue # don't draw boxes if currently lost/occluded
                    
                box = track["box"].astype(int)
                class_name = track["label"]
                color = self.get_track_color(track_id)
                
                # Draw bounding box
                cv2.rectangle(frame_resized, (box[0], box[1]), (box[2], box[3]), color, 2)
                
                # Draw label banner
                lbl_text = f"ID {track_id} - {class_name.capitalize()}"
                cv2.putText(frame_resized, lbl_text, (box[0], max(15, box[1] - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)
                
                # Draw trailing trail dots
                trail = track["trail"]
                for pt_idx in range(1, len(trail)):
                    cv2.line(frame_resized, trail[pt_idx-1], trail[pt_idx], color, 2)
                    
            # Push results to GUI queue
            try:
                # If queue is full, drop older items to prevent lag
                if self.frame_queue.full():
                    try:
                        self.frame_queue.get_nowait()
                    except queue.Empty:
                        pass
                self.frame_queue.put_nowait((frame_resized, fps, len([t for t in tracks.values() if t["lost"] == 0])))
            except queue.Full:
                pass
                
        # Cleanup
        self.root.after(0, self.stop_processing)
        
    def update_gui_frame(self):
        if not self.is_running:
            return
            
        try:
            # Check if queue has a frame
            frame, fps, object_count = self.frame_queue.get_nowait()
            
            # Convert OpenCV BGR to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Convert to PIL and PhotoImage
            pil_img = Image.fromarray(rgb_frame)
            
            # Get container size
            canvas_w = self.video_canvas.winfo_width()
            canvas_h = self.video_canvas.winfo_height()
            
            # Dynamically resize to fit window cleanly
            if canvas_w > 100 and canvas_h > 100:
                pil_img = pil_img.resize((canvas_w, canvas_h), Image.Resampling.LANCZOS)
                
            photo = ImageTk.PhotoImage(pil_img)
            self.video_canvas.config(image=photo)
            self.video_canvas.image = photo
            
            # Update metrics labels
            self.fps_lbl.config(text=f"FPS: {fps:.1f}")
            self.objects_lbl.config(text=f"Tracking: {object_count} objects")
            
        except queue.Empty:
            pass
            
        # Re-schedule poll
        if self.is_running:
            self.root.after(15, self.update_gui_frame)

if __name__ == "__main__":
    root = tk.Tk()
    app = ObjectDetectorApp(root)
    
    # Safely quit OpenCV window on closing
    def on_closing():
        app.stop_processing()
        root.destroy()
        
    root.protocol("WM_DELETE_WINDOW", on_closing)
    root.mainloop()
