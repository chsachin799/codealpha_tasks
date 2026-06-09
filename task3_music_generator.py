import tkinter as tk
from tkinter import ttk, messagebox
import threading
import os
import urllib.request
import queue
import sys

# Try imports
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from music21 import converter, instrument, note, chord, stream
    import pygame
    import matplotlib
    matplotlib.use("TkAgg")
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure
except ImportError as e:
    messagebox.showerror(
        "Dependency Error",
        f"Missing package: {e.name}\nPlease install dependencies: pip install torch music21 pygame matplotlib"
    )

# PyTorch LSTM Model
class MusicLSTM(nn.Module):
    def __init__(self, vocab_size, embedding_dim=64, hidden_dim=128, num_layers=1):
        super(MusicLSTM, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)
        
    def forward(self, x):
        embedded = self.embedding(x)
        lstm_out, _ = self.lstm(embedded)
        # Get output from last sequence element
        last_out = lstm_out[:, -1, :]
        logits = self.fc(last_out)
        return logits

class MusicGeneratorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("AI Music Generator (PyTorch LSTM)")
        self.root.geometry("950x600")
        self.root.configure(bg="#1e222b")
        self.root.minsize(800, 500)
        
        pygame.mixer.init()
        
        # State variables
        self.dataset_prepared = False
        self.is_training = False
        self.is_generating = False
        self.playing_midi = False
        self.notes_data = []
        self.vocab = []
        self.note_to_int = {}
        self.int_to_note = {}
        
        # Training queues & plotting data
        self.train_queue = queue.Queue()
        self.epochs_run = []
        self.losses = []
        
        self.create_widgets()
        
    def create_widgets(self):
        # Header
        header = tk.Frame(self.root, bg="#21252b", pady=15)
        header.pack(fill=tk.X)
        tk.Label(
            header, 
            text="🎵 AI MUSIC GENERATION WITH LSTM", 
            font=("Segoe UI", 14, "bold"), 
            fg="#528bff", 
            bg="#21252b"
        )
        header.pack()
        
        # Main Split Frame
        main_frame = tk.Frame(self.root, bg="#1e222b", padx=20, pady=10)
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Left Panel (Controls)
        left_panel = tk.LabelFrame(
            main_frame, 
            text=" Settings & Controls ", 
            bg="#1e222b", 
            fg="#abb2bf", 
            font=("Segoe UI", 10, "bold"),
            padx=15, 
            pady=15,
            bd=1,
            relief=tk.FLAT,
            highlightthickness=1,
            highlightbackground="#3e4451"
        )
        left_panel.place(relx=0.0, rely=0.0, relwidth=0.45, relheight=1.0)
        
        # Buttons Frame
        btn_frame = tk.Frame(left_panel, bg="#1e222b")
        btn_frame.pack(fill=tk.X, pady=(0, 15))
        
        self.prep_btn = tk.Button(
            btn_frame, 
            text="1. Prepare Dataset", 
            bg="#528bff", 
            fg="#ffffff", 
            activebackground="#4078e2", 
            activeforeground="#ffffff", 
            bd=0, 
            cursor="hand2", 
            command=self.prepare_dataset,
            font=("Segoe UI", 9, "bold"),
            pady=8
        )
        self.prep_btn.pack(fill=tk.X, pady=5)
        
        # Parameters Frame
        params_frame = tk.Frame(left_panel, bg="#1e222b")
        params_frame.pack(fill=tk.X, pady=10)
        
        # Epochs Slider
        tk.Label(params_frame, text="Training Epochs:", fg="#abb2bf", bg="#1e222b").grid(row=0, column=0, sticky="w", pady=5)
        self.epochs_var = tk.IntVar(value=30)
        self.epochs_slider = tk.Scale(
            params_frame, 
            from_=5, 
            to=100, 
            orient=tk.HORIZONTAL, 
            variable=self.epochs_var, 
            bg="#1e222b", 
            fg="#ffffff", 
            troughcolor="#282c34", 
            highlightthickness=0,
            bd=0
        )
        self.epochs_slider.grid(row=0, column=1, sticky="we", padx=10, pady=5)
        
        # Sequence Length Slider
        tk.Label(params_frame, text="Seq Length (Memory):", fg="#abb2bf", bg="#1e222b").grid(row=1, column=0, sticky="w", pady=5)
        self.seq_len_var = tk.IntVar(value=16)
        self.seq_len_slider = tk.Scale(
            params_frame, 
            from_=8, 
            to=32, 
            orient=tk.HORIZONTAL, 
            variable=self.seq_len_var, 
            bg="#1e222b", 
            fg="#ffffff", 
            troughcolor="#282c34", 
            highlightthickness=0,
            bd=0
        )
        self.seq_len_slider.grid(row=1, column=1, sticky="we", padx=10, pady=5)
        
        # Temperature Slider
        tk.Label(params_frame, text="Creativity (Temp):", fg="#abb2bf", bg="#1e222b").grid(row=2, column=0, sticky="w", pady=5)
        self.temp_var = tk.DoubleVar(value=1.0)
        self.temp_slider = tk.Scale(
            params_frame, 
            from_=0.2, 
            to=2.0, 
            resolution=0.1,
            orient=tk.HORIZONTAL, 
            variable=self.temp_var, 
            bg="#1e222b", 
            fg="#ffffff", 
            troughcolor="#282c34", 
            highlightthickness=0,
            bd=0
        )
        self.temp_slider.grid(row=2, column=1, sticky="we", padx=10, pady=5)
        
        params_frame.columnconfigure(1, weight=1)
        
        # Train Button
        self.train_btn = tk.Button(
            left_panel, 
            text="2. Train Model", 
            bg="#2c313c", 
            fg="#abb2bf", 
            activebackground="#3e4451", 
            activeforeground="#ffffff", 
            bd=0, 
            cursor="hand2", 
            command=self.start_training,
            font=("Segoe UI", 9, "bold"),
            pady=8,
            state=tk.DISABLED
        )
        self.train_btn.pack(fill=tk.X, pady=5)
        
        # Generate Button
        self.gen_btn = tk.Button(
            left_panel, 
            text="3. Generate Music", 
            bg="#2c313c", 
            fg="#abb2bf", 
            activebackground="#3e4451", 
            activeforeground="#ffffff", 
            bd=0, 
            cursor="hand2", 
            command=self.start_generation,
            font=("Segoe UI", 9, "bold"),
            pady=8,
            state=tk.DISABLED
        )
        self.gen_btn.pack(fill=tk.X, pady=5)
        
        # Play / Stop Frame
        play_frame = tk.Frame(left_panel, bg="#1e222b")
        play_frame.pack(fill=tk.X, pady=15)
        
        self.play_btn = tk.Button(
            play_frame, 
            text="▶ Play", 
            bg="#2c313c", 
            fg="#abb2bf", 
            activebackground="#3e4451", 
            activeforeground="#ffffff", 
            bd=0, 
            cursor="hand2", 
            command=self.play_music,
            font=("Segoe UI", 9, "bold"),
            pady=8,
            state=tk.DISABLED,
            width=12
        )
        self.play_btn.pack(side=tk.LEFT, padx=(0, 10), expand=True, fill=tk.X)
        
        self.stop_btn = tk.Button(
            play_frame, 
            text="■ Stop", 
            bg="#2c313c", 
            fg="#abb2bf", 
            activebackground="#3e4451", 
            activeforeground="#ffffff", 
            bd=0, 
            cursor="hand2", 
            command=self.stop_music,
            font=("Segoe UI", 9, "bold"),
            pady=8,
            state=tk.DISABLED,
            width=12
        )
        self.stop_btn.pack(side=tk.LEFT, expand=True, fill=tk.X)
        
        # Status Log
        tk.Label(left_panel, text="System Log:", fg="#abb2bf", bg="#1e222b", font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(10, 2))
        self.log_box = tk.Text(
            left_panel, 
            bg="#282c34", 
            fg="#98c379", 
            insertbackground="#528bff",
            bd=0, 
            font=("Consolas", 9),
            height=6,
            padx=5,
            pady=5
        )
        self.log_box.pack(fill=tk.BOTH, expand=True)
        self.log_box.config(state=tk.DISABLED)
        
        # Right Panel (Visualizer/Plot)
        right_panel = tk.Frame(main_frame, bg="#1e222b")
        right_panel.place(relx=0.48, rely=0.0, relwidth=0.52, relheight=1.0)
        
        # Graph container
        self.graph_frame = tk.LabelFrame(
            right_panel, 
            text=" Live Training Loss ", 
            bg="#1e222b", 
            fg="#abb2bf", 
            font=("Segoe UI", 10, "bold"),
            bd=1,
            relief=tk.FLAT,
            highlightthickness=1,
            highlightbackground="#3e4451"
        )
        self.graph_frame.place(relx=0.0, rely=0.0, relwidth=1.0, relheight=0.58)
        
        # Matplotlib Graph Setup
        self.fig = Figure(figsize=(5, 3), dpi=100, facecolor="#1e222b")
        self.ax = self.fig.add_subplot(111)
        self.ax.set_facecolor("#282c34")
        self.ax.set_xlabel("Epoch", color="white")
        self.ax.set_ylabel("Loss", color="white")
        self.ax.tick_params(colors="white")
        self.ax.spines["bottom"].set_color("#3e4451")
        self.ax.spines["top"].set_color("#3e4451")
        self.ax.spines["left"].set_color("#3e4451")
        self.ax.spines["right"].set_color("#3e4451")
        
        self.canvas_plot = FigureCanvasTkAgg(self.fig, master=self.graph_frame)
        self.canvas_plot.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Generated output preview
        self.notes_frame = tk.LabelFrame(
            right_panel, 
            text=" Generated Note Sequence ", 
            bg="#1e222b", 
            fg="#abb2bf", 
            font=("Segoe UI", 10, "bold"),
            bd=1,
            relief=tk.FLAT,
            highlightthickness=1,
            highlightbackground="#3e4451"
        )
        self.notes_frame.place(relx=0.0, rely=0.6, relwidth=1.0, relheight=0.40)
        
        self.notes_preview = tk.Text(
            self.notes_frame, 
            bg="#282c34", 
            fg="#abb2bf", 
            bd=0, 
            font=("Consolas", 10),
            padx=10, 
            pady=10
        )
        self.notes_preview.pack(fill=tk.BOTH, expand=True)
        
    def log(self, text):
        self.log_box.config(state=tk.NORMAL)
        self.log_box.insert(tk.END, text + "\n")
        self.log_box.see(tk.END)
        self.log_box.config(state=tk.DISABLED)
        
    def create_offline_dataset(self):
        os.makedirs("dataset", exist_ok=True)
        self.log("Generating classical MIDI sequences offline...")
        
        # Create 4 beautiful, distinct classical arpeggios/melodies
        melodies = [
            # C major Bach prelude arpeggio motif
            ["C4", "E4", "G4", "C5", "E5", "C5", "G4", "E4", "C4", "E4", "G4", "C5", "E5", "C5", "G4", "E4"],
            # C major subdominant change
            ["C4", "D4", "F4", "A4", "D5", "A4", "F4", "D4", "C4", "D4", "F4", "A4", "D5", "A4", "F4", "D4"],
            # G dominant 7th arpeggio
            ["B3", "D4", "F4", "G4", "D5", "G4", "F4", "D4", "B3", "D4", "F4", "G4", "D5", "G4", "F4", "D4"],
            # A minor classical cadence
            ["A3", "C4", "E4", "A4", "C5", "A4", "E4", "C4", "F3", "A3", "C4", "F4", "A4", "F4", "C4", "A3"]
        ]
        
        for idx, notes in enumerate(melodies):
            s = stream.Stream()
            s.append(instrument.Piano())
            for n_str in notes:
                n = note.Note(n_str)
                n.quarterLength = 0.5 # eighth notes
                s.append(n)
            s.write("midi", fp=f"dataset/motif_{idx}.mid")
        self.log("Offline dataset motifs created in './dataset/' folder.")
        
    def prepare_dataset(self):
        self.prep_btn.config(state=tk.DISABLED)
        self.log("Preparing classical music dataset...")
        
        def runner():
            try:
                # Try downloading online classical Bach MIDI
                os.makedirs("dataset", exist_ok=True)
                download_urls = [
                    "https://raw.githubusercontent.com/byrdofrey/bach-midi/master/midi/prelude1.mid",
                    "https://raw.githubusercontent.com/byrdofrey/bach-midi/master/midi/prelude2.mid"
                ]
                
                downloaded_files = []
                for i, url in enumerate(download_urls):
                    try:
                        self.log(f"Attempting to download Bach Prelude {i+1}...")
                        dest = f"dataset/bach_prelude_{i+1}.mid"
                        urllib.request.urlretrieve(url, dest)
                        downloaded_files.append(dest)
                        self.log(f"Successfully downloaded {dest}")
                    except Exception as de:
                        self.log(f"Download failed for {url} (expected behavior offline)")
                        
                # If no online files downloaded, use programmatic generator
                if not downloaded_files:
                    self.create_offline_dataset()
                    
                # Read files in dataset folder
                files = [os.path.join("dataset", f) for f in os.listdir("dataset") if f.endswith(".mid")]
                if not files:
                    raise Exception("No MIDI files available for parsing.")
                    
                self.log(f"Parsing {len(files)} MIDI files using music21...")
                
                notes = []
                for file_path in files:
                    self.log(f"Parsing file: {os.path.basename(file_path)}")
                    midi = converter.parse(file_path)
                    notes_to_parse = None
                    parts = instrument.partitionByInstrument(midi)
                    if parts: # has parts
                        notes_to_parse = parts.parts[0].recurse()
                    else: # flat notes
                        notes_to_parse = midi.flat.notes
                        
                    for element in notes_to_parse:
                        if isinstance(element, note.Note):
                            notes.append(str(element.pitch))
                        elif isinstance(element, chord.Chord):
                            # Represent chords by pitch names joined by dots
                            notes.append(".".join(str(n.pitch) for n in element.notes))
                            
                if not notes:
                    raise Exception("Could not extract any notes from the files.")
                    
                self.notes_data = notes
                self.vocab = sorted(list(set(notes)))
                self.note_to_int = {n: i for i, n in enumerate(self.vocab)}
                self.int_to_note = {i: n for i, n in enumerate(self.vocab)}
                
                self.log(f"Parsed {len(notes)} total notes/chords.")
                self.log(f"Vocabulary Size: {len(self.vocab)} unique patterns.")
                
                self.dataset_prepared = True
                self.root.after(0, self.dataset_ready_ui)
            except Exception as ex:
                self.root.after(0, lambda: messagebox.showerror("Dataset Error", f"Failed to prepare dataset: {ex}"))
                self.root.after(0, lambda: self.prep_btn.config(state=tk.NORMAL))
                
        threading.Thread(target=runner, daemon=True).start()
        
    def dataset_ready_ui(self):
        self.prep_btn.config(text="✓ Dataset Prepared", bg="#2c313c", fg="#98c379")
        self.train_btn.config(state=tk.NORMAL, bg="#528bff", fg="#ffffff")
        self.log("Dataset is ready. You can now train the PyTorch LSTM network.")
        
    def start_training(self):
        if not self.dataset_prepared:
            return
        self.train_btn.config(state=tk.DISABLED)
        self.prep_btn.config(state=tk.DISABLED)
        self.is_training = True
        
        # Get settings
        epochs = self.epochs_var.get()
        seq_len = self.seq_len_var.get()
        
        self.log(f"Configuring LSTM network (Seq Length: {seq_len}, Epochs: {epochs})...")
        
        # Prepare network dataset
        X = []
        y = []
        for i in range(len(self.notes_data) - seq_len):
            seq_in = self.notes_data[i:i + seq_len]
            note_out = self.notes_data[i + seq_len]
            X.append([self.note_to_int[char] for char in seq_in])
            y.append(self.note_to_int[note_out])
            
        if len(X) == 0:
            messagebox.showerror("Error", "Dataset is too small for the selected sequence length. Try a smaller sequence length.")
            self.train_btn.config(state=tk.NORMAL)
            return
            
        X_tensor = torch.tensor(X, dtype=torch.long)
        y_tensor = torch.tensor(y, dtype=torch.long)
        
        # Reset charts
        self.epochs_run = []
        self.losses = []
        self.ax.clear()
        self.ax.set_facecolor("#282c34")
        self.ax.set_xlabel("Epoch", color="white")
        self.ax.set_ylabel("Loss", color="white")
        self.ax.tick_params(colors="white")
        self.canvas_plot.draw()
        
        # Run training loop in background
        def train_runner():
            vocab_size = len(self.vocab)
            # Instantiate model, optimizer, loss function
            model = MusicLSTM(vocab_size)
            criterion = nn.CrossEntropyLoss()
            optimizer = optim.Adam(model.parameters(), lr=0.005)
            
            self.log("Starting training loop on CPU...")
            
            for epoch in range(1, epochs + 1):
                model.train()
                optimizer.zero_grad()
                
                outputs = model(X_tensor)
                loss = criterion(outputs, y_tensor)
                
                loss.backward()
                optimizer.step()
                
                loss_val = loss.item()
                
                # Push progress
                self.train_queue.put((epoch, loss_val))
                
            # Save final model
            self.model = model
            self.train_queue.put(("DONE", None))
            
        threading.Thread(target=train_runner, daemon=True).start()
        self.root.after(100, self.check_training_progress)
        
    def check_training_progress(self):
        try:
            while True:
                epoch, loss_val = self.train_queue.get_nowait()
                if epoch == "DONE":
                    self.is_training = False
                    self.log("✓ LSTM training completed!")
                    self.train_btn.config(text="✓ Re-train Model", state=tk.NORMAL)
                    self.gen_btn.config(state=tk.NORMAL, bg="#528bff", fg="#ffffff")
                    return
                else:
                    self.log(f"Epoch {epoch}/{self.epochs_slider.get()} - Loss: {loss_val:.4f}")
                    self.epochs_run.append(epoch)
                    self.losses.append(loss_val)
                    self.update_plot()
        except queue.Empty:
            pass
            
        if self.is_training:
            self.root.after(100, self.check_training_progress)
            
    def update_plot(self):
        self.ax.clear()
        self.ax.set_facecolor("#282c34")
        self.ax.set_xlabel("Epoch", color="white")
        self.ax.set_ylabel("Loss", color="white")
        self.ax.tick_params(colors="white")
        self.ax.plot(self.epochs_run, self.losses, color="#528bff", linewidth=2)
        self.ax.spines["bottom"].set_color("#3e4451")
        self.ax.spines["top"].set_color("#3e4451")
        self.ax.spines["left"].set_color("#3e4451")
        self.ax.spines["right"].set_color("#3e4451")
        self.canvas_plot.draw()
        
    def start_generation(self):
        if not hasattr(self, 'model'):
            messagebox.showwarning("Warning", "Please train the LSTM model first.")
            return
            
        self.gen_btn.config(state=tk.DISABLED)
        self.log("Generating new classical melody sequence...")
        
        temp = self.temp_var.get()
        seq_len = self.seq_len_var.get()
        
        def runner():
            try:
                self.model.eval()
                # Pick a random starting seed sequence
                start_index = torch.randint(0, len(self.notes_data) - seq_len, (1,)).item()
                seed_seq = self.notes_data[start_index:start_index + seq_len]
                
                input_pattern = [self.note_to_int[char] for char in seed_seq]
                generated_output = []
                
                # Generate 48 notes
                for note_index in range(48):
                    prediction_input = torch.tensor([input_pattern], dtype=torch.long)
                    
                    with torch.no_grad():
                        logits = self.model(prediction_input)
                        
                    # Apply temperature scaling
                    logits = logits / max(temp, 0.01)
                    probabilities = torch.softmax(logits, dim=1).flatten()
                    
                    # Sample note based on probabilities
                    predicted_idx = torch.multinomial(probabilities, 1).item()
                    result_note = self.int_to_note[predicted_idx]
                    
                    generated_output.append(result_note)
                    input_pattern.append(predicted_idx)
                    input_pattern = input_pattern[1:] # slide window
                    
                # Format notes preview text
                self.root.after(0, lambda: self.notes_preview.delete("1.0", tk.END))
                self.root.after(0, lambda: self.notes_preview.insert("1.0", " -> ".join(generated_output)))
                
                # Save as MIDI
                output_notes = []
                offset = 0
                for pattern in generated_output:
                    # Chord represented by notes separated by dot (e.g. C4.E4.G4)
                    if "." in pattern:
                        notes_in_chord = pattern.split(".")
                        chord_notes = []
                        for current_note in notes_in_chord:
                            new_note = note.Note(current_note)
                            new_note.storedInstrument = instrument.Piano()
                            chord_notes.append(new_note)
                        new_chord = chord.Chord(chord_notes)
                        new_chord.offset = offset
                        output_notes.append(new_chord)
                    else:
                        new_note = note.Note(pattern)
                        new_note.offset = offset
                        new_note.storedInstrument = instrument.Piano()
                        output_notes.append(new_note)
                    offset += 0.5  # standard eighth note duration
                    
                midi_stream = stream.Stream(output_notes)
                midi_filename = "generated_ai_melody.mid"
                midi_stream.write("midi", fp=midi_filename)
                
                self.log(f"✓ Melody generated and saved as '{midi_filename}'.")
                self.root.after(0, self.generation_done_ui)
            except Exception as e:
                self.root.after(0, lambda: messagebox.showerror("Generation Error", f"Error generating music: {e}"))
                self.root.after(0, lambda: self.gen_btn.config(state=tk.NORMAL))
                
        threading.Thread(target=runner, daemon=True).start()
        
    def generation_done_ui(self):
        self.gen_btn.config(state=tk.NORMAL)
        self.play_btn.config(state=tk.NORMAL, bg="#98c379", fg="#1e222b")
        self.stop_btn.config(state=tk.NORMAL, bg="#e06c75", fg="#1e222b")
        
    def play_music(self):
        midi_filename = "generated_ai_melody.mid"
        if not os.path.exists(midi_filename):
            messagebox.showwarning("Warning", "No generated music file found.")
            return
            
        try:
            self.log("Playing generated MIDI audio...")
            pygame.mixer.music.load(midi_filename)
            pygame.mixer.music.play()
            self.playing_midi = True
            self.play_btn.config(text="Playing...", state=tk.DISABLED)
        except Exception as e:
            messagebox.showerror("Player Error", f"Could not play MIDI file: {e}")
            
    def stop_music(self):
        if self.playing_midi:
            pygame.mixer.music.stop()
            self.playing_midi = False
            self.play_btn.config(text="▶ Play", state=tk.NORMAL)
            self.log("MIDI playback stopped.")

if __name__ == "__main__":
    root = tk.Tk()
    app = MusicGeneratorApp(root)
    
    def on_closing():
        try:
            pygame.mixer.quit()
        except:
            pass
        root.destroy()
        
    root.protocol("WM_DELETE_WINDOW", on_closing)
    root.mainloop()
