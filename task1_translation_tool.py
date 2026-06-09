import tkinter as tk
from tkinter import ttk, messagebox
import threading
import os
import tempfile
import sys

# Try importing dependencies; we will show an error if they are not installed yet
try:
    from deep_translator import GoogleTranslator
    import pyperclip
    from gtts import gTTS
    import pygame
    pygame.mixer.init()
except ImportError as e:
    messagebox.showerror(
        "Dependency Error",
        f"Missing package: {e.name}\nPlease install dependencies: pip install deep-translator gTTS pygame pyperclip"
    )

# Popular languages with codes
LANGUAGES = {
    'Auto Detect': 'auto',
    'English': 'en',
    'Spanish': 'es',
    'French': 'fr',
    'German': 'de',
    'Italian': 'it',
    'Portuguese': 'pt',
    'Chinese (Simplified)': 'zh-CN',
    'Chinese (Traditional)': 'zh-TW',
    'Japanese': 'ja',
    'Korean': 'ko',
    'Russian': 'ru',
    'Arabic': 'ar',
    'Hindi': 'hi',
    'Bengali': 'bn',
    'Turkish': 'tr',
    'Dutch': 'nl',
    'Polish': 'pl',
    'Vietnamese': 'vi',
    'Thai': 'th',
    'Swedish': 'sv',
    'Greek': 'el',
    'Czech': 'cs',
    'Danish': 'da',
    'Finnish': 'fi',
    'Romanian': 'ro',
    'Hungarian': 'hu',
    'Ukrainian': 'uk',
    'Indonesian': 'id',
    'Malay': 'ms',
    'Hebrew': 'he'
}

class TranslationApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Antigravity Translator")
        self.root.geometry("900x550")
        self.root.configure(bg="#1e222b")
        
        # Window styling
        self.root.option_add("*Font", ("Segoe UI", 10))
        
        # Set min size
        self.root.minsize(700, 450)
        
        # Configure styles
        self.style = ttk.Style()
        self.style.theme_use('clam')
        
        # Custom styles
        self.style.configure("TCombobox", fieldbackground="#282c34", background="#3e4451", foreground="white")
        self.style.map("TCombobox", fieldbackground=[('readonly', '#282c34')], foreground=[('readonly', 'white')])
        
        # State variables
        self.is_translating = False
        self.is_speaking = False
        
        self.create_widgets()
        
    def create_widgets(self):
        # Header title
        header_frame = tk.Frame(self.root, bg="#1e222b", pady=15)
        header_frame.pack(fill=tk.X)
        
        header_label = tk.Label(
            header_frame, 
            text="LANGUAGE TRANSLATION TOOL", 
            font=("Segoe UI", 16, "bold"), 
            fg="#528bff", 
            bg="#1e222b"
        )
        header_label.pack()
        
        # Main container with two columns
        main_frame = tk.Frame(self.root, bg="#1e222b", padx=20, pady=10)
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Left Panel (Source)
        left_panel = tk.Frame(main_frame, bg="#1e222b")
        left_panel.place(relx=0.0, rely=0.0, relwidth=0.46, relheight=1.0)
        
        # Left Label and Dropdown
        left_header = tk.Frame(left_panel, bg="#1e222b")
        left_header.pack(fill=tk.X, pady=(0, 5))
        
        tk.Label(left_header, text="Source Language:", fg="#abb2bf", bg="#1e222b", font=("Segoe UI", 10, "bold")).pack(side=tk.LEFT)
        
        self.src_lang_combobox = ttk.Combobox(
            left_header, 
            values=list(LANGUAGES.keys()), 
            state="readonly", 
            width=20
        )
        self.src_lang_combobox.set("Auto Detect")
        self.src_lang_combobox.pack(side=tk.LEFT, padx=10)
        
        # Left Text Box
        self.src_text = tk.Text(
            left_panel, 
            bg="#282c34", 
            fg="#ffffff", 
            insertbackground="#528bff",
            bd=0, 
            highlightthickness=1, 
            highlightbackground="#3e4451", 
            highlightcolor="#528bff",
            font=("Segoe UI", 11),
            padx=10, 
            pady=10,
            undo=True
        )
        self.src_text.pack(fill=tk.BOTH, expand=True, pady=(5, 10))
        self.src_text.focus()
        
        # Controls Frame (Middle buttons)
        middle_panel = tk.Frame(main_frame, bg="#1e222b")
        middle_panel.place(relx=0.46, rely=0.0, relwidth=0.08, relheight=1.0)
        
        # Swap Button
        self.swap_btn = tk.Button(
            middle_panel, 
            text="⇄", 
            font=("Segoe UI", 16, "bold"), 
            bg="#3e4451", 
            fg="#ffffff", 
            activebackground="#4b5263", 
            activeforeground="#ffffff", 
            bd=0, 
            cursor="hand2", 
            command=self.swap_languages,
            width=3
        )
        self.swap_btn.pack(pady=(40, 10))
        
        # Translate Button
        self.translate_btn = tk.Button(
            middle_panel, 
            text="TRANSLATE", 
            font=("Segoe UI", 9, "bold"), 
            bg="#528bff", 
            fg="#ffffff", 
            activebackground="#4078e2", 
            activeforeground="#ffffff", 
            bd=0, 
            cursor="hand2", 
            command=self.start_translation,
            padx=5,
            pady=10,
            wraplength=70
        )
        self.translate_btn.pack(fill=tk.X, pady=10)
        
        # Clear Button
        self.clear_btn = tk.Button(
            middle_panel, 
            text="Clear", 
            font=("Segoe UI", 10), 
            bg="#3e4451", 
            fg="#abb2bf", 
            activebackground="#4b5263", 
            activeforeground="#ffffff", 
            bd=0, 
            cursor="hand2", 
            command=self.clear_text,
            height=1
        )
        self.clear_btn.pack(fill=tk.X, pady=10)
        
        # Right Panel (Target)
        right_panel = tk.Frame(main_frame, bg="#1e222b")
        right_panel.place(relx=0.54, rely=0.0, relwidth=0.46, relheight=1.0)
        
        # Right Label and Dropdown
        right_header = tk.Frame(right_panel, bg="#1e222b")
        right_header.pack(fill=tk.X, pady=(0, 5))
        
        tk.Label(right_header, text="Target Language:", fg="#abb2bf", bg="#1e222b", font=("Segoe UI", 10, "bold")).pack(side=tk.LEFT)
        
        self.dest_lang_combobox = ttk.Combobox(
            right_header, 
            values=[k for k in LANGUAGES.keys() if k != 'Auto Detect'], 
            state="readonly", 
            width=20
        )
        self.dest_lang_combobox.set("Spanish")
        self.dest_lang_combobox.pack(side=tk.LEFT, padx=10)
        
        # Right Text Box (Read Only output, but allows selecting text)
        self.dest_text = tk.Text(
            right_panel, 
            bg="#282c34", 
            fg="#ffffff", 
            insertbackground="#528bff",
            bd=0, 
            highlightthickness=1, 
            highlightbackground="#3e4451", 
            highlightcolor="#528bff",
            font=("Segoe UI", 11),
            padx=10, 
            pady=10
        )
        self.dest_text.pack(fill=tk.BOTH, expand=True, pady=(5, 10))
        
        # Utility buttons under target text box (Copy, Speak)
        utils_frame = tk.Frame(right_panel, bg="#1e222b")
        utils_frame.pack(fill=tk.X, side=tk.BOTTOM, pady=(0, 5))
        
        self.copy_btn = tk.Button(
            utils_frame, 
            text="📋 Copy Translation", 
            bg="#3e4451", 
            fg="#ffffff", 
            activebackground="#4b5263", 
            activeforeground="#ffffff", 
            bd=0, 
            cursor="hand2", 
            command=self.copy_translation,
            padx=10, 
            pady=5
        )
        self.copy_btn.pack(side=tk.LEFT, padx=(0, 10))
        
        self.speak_btn = tk.Button(
            utils_frame, 
            text="🔊 Read Aloud", 
            bg="#3e4451", 
            fg="#ffffff", 
            activebackground="#4b5263", 
            activeforeground="#ffffff", 
            bd=0, 
            cursor="hand2", 
            command=self.read_aloud,
            padx=10, 
            pady=5
        )
        self.speak_btn.pack(side=tk.LEFT)
        
        # Status Bar
        self.status_bar = tk.Label(
            self.root, 
            text="Ready", 
            bd=1, 
            relief=tk.SUNKEN, 
            anchor=tk.W, 
            bg="#282c34", 
            fg="#abb2bf",
            padx=10,
            pady=4,
            font=("Segoe UI", 9)
        )
        self.status_bar.pack(fill=tk.X, side=tk.BOTTOM)
        
        # Bind keyboard shortcuts
        self.src_text.bind("<Control-Return>", lambda e: self.start_translation())
        
    def swap_languages(self):
        src = self.src_lang_combobox.get()
        dest = self.dest_lang_combobox.get()
        
        # If source is Auto Detect, swap is not fully symmetrical, assign target to English
        if src == "Auto Detect":
            src = "English"
            
        self.src_lang_combobox.set(dest)
        self.dest_lang_combobox.set(src)
        
        # Swap text contents
        src_val = self.src_text.get("1.0", tk.END).strip()
        dest_val = self.dest_text.get("1.0", tk.END).strip()
        
        self.src_text.delete("1.0", tk.END)
        self.src_text.insert("1.0", dest_val)
        
        self.dest_text.delete("1.0", tk.END)
        self.dest_text.insert("1.0", src_val)
        
    def clear_text(self):
        self.src_text.delete("1.0", tk.END)
        self.dest_text.delete("1.0", tk.END)
        self.set_status("Ready")
        
    def set_status(self, text):
        self.status_bar.config(text=text)
        
    def copy_translation(self):
        translation = self.dest_text.get("1.0", tk.END).strip()
        if translation:
            try:
                pyperclip.copy(translation)
                self.set_status("Copied to clipboard!")
            except Exception as e:
                messagebox.showerror("Clipboard Error", f"Could not copy text: {e}")
        else:
            self.set_status("Nothing to copy.")
            
    def read_aloud(self):
        if self.is_speaking:
            self.set_status("Audio already playing...")
            return
            
        text = self.dest_text.get("1.0", tk.END).strip()
        dest_lang_name = self.dest_lang_combobox.get()
        lang_code = LANGUAGES.get(dest_lang_name)
        
        if not text:
            self.set_status("No text to read.")
            return
            
        if lang_code == 'auto':
            lang_code = 'en'
            
        self.is_speaking = True
        self.set_status(f"Generating speech for {dest_lang_name}...")
        
        def play_thread():
            try:
                # Online gTTS
                tts = gTTS(text=text, lang=lang_code)
                with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as fp:
                    temp_filename = fp.name
                tts.save(temp_filename)
                
                self.set_status("Playing audio...")
                pygame.mixer.music.load(temp_filename)
                pygame.mixer.music.play()
                while pygame.mixer.music.get_busy():
                    pygame.time.Clock().tick(10)
                pygame.mixer.music.unload()
                
                # Try deleting the file
                try:
                    os.remove(temp_filename)
                except Exception:
                    pass
                self.set_status("Ready")
            except Exception as e:
                # Fallback to local Windows SAPI5 Speech Synthesizer if possible
                try:
                    self.set_status("Using offline Speech Synthesizer...")
                    import win32com.client
                    speaker = win32com.client.Dispatch("SAPI.SpVoice")
                    speaker.Speak(text)
                    self.set_status("Ready")
                except Exception as e2:
                    self.set_status(f"Speech failed: {e}")
            finally:
                self.is_speaking = False
                
        threading.Thread(target=play_thread, daemon=True).start()
        
    def start_translation(self):
        if self.is_translating:
            return
            
        text = self.src_text.get("1.0", tk.END).strip()
        if not text:
            self.set_status("Please enter text to translate.")
            return
            
        src_lang_name = self.src_lang_combobox.get()
        dest_lang_name = self.dest_lang_combobox.get()
        
        src_code = LANGUAGES.get(src_lang_name)
        dest_code = LANGUAGES.get(dest_lang_name)
        
        self.is_translating = True
        self.set_status(f"Translating from {src_lang_name} to {dest_lang_name}...")
        self.translate_btn.config(state=tk.DISABLED)
        
        def translation_thread():
            try:
                # Initialize Translator
                translator = GoogleTranslator(source=src_code, target=dest_code)
                translated_text = translator.translate(text)
                
                # Update UI inside main thread safely
                self.root.after(0, self.update_translation_ui, translated_text)
            except Exception as e:
                self.root.after(0, self.handle_translation_error, str(e))
                
        threading.Thread(target=translation_thread, daemon=True).start()
        
    def update_translation_ui(self, result):
        self.dest_text.delete("1.0", tk.END)
        self.dest_text.insert("1.0", result)
        self.translate_btn.config(state=tk.NORMAL)
        self.is_translating = False
        self.set_status("Translation completed successfully.")
        
    def handle_translation_error(self, err_msg):
        self.translate_btn.config(state=tk.NORMAL)
        self.is_translating = False
        self.set_status(f"Translation failed: {err_msg}")
        messagebox.showerror("Translation Error", f"Failed to translate:\n{err_msg}\nPlease check your network connection.")

if __name__ == "__main__":
    root = tk.Tk()
    app = TranslationApp(root)
    
    # Simple cleanup handler
    def on_closing():
        try:
            pygame.mixer.quit()
        except:
            pass
        root.destroy()
        
    root.protocol("WM_DELETE_WINDOW", on_closing)
    root.mainloop()
