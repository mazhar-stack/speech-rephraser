import tkinter as tk
from tkinter import filedialog, scrolledtext, messagebox, ttk
import threading
import traceback
from pydub import AudioSegment

from utils import init_models, transcribe_audio, check_toxicity, rephrase_text

# -----------------------------
# Color Theme
# -----------------------------
PRIMARY_BG = "#f0f8ff"     # Alice Blue
HEADER_BG = "#4682b4"      # Steel Blue
TEXT_BG   = "#ffffff"      # White
TEXT_FG   = "#333333"      # Dark Gray
BUTTON_BG = "#87cefa"      # Light Sky Blue
ERROR_FG  = "#b22222"      # Firebrick

# -----------------------------
# Root Window
# -----------------------------
root = tk.Tk()
root.title("Speech Rephraser")
root.geometry("800x600")
root.configure(bg=PRIMARY_BG)
root.resizable(False, False)

# -----------------------------
# Theme Styling
# -----------------------------
style = ttk.Style()
style.theme_use('clam')
style.configure("TButton",
    background=BUTTON_BG,
    foreground="black",
    font=('Arial', 10, 'bold'),
    padding=6
)
style.map("TButton",
    background=[('active', '#add8e6')]
)

audio_path_var = tk.StringVar()

# -----------------------------
# File Info Display
# -----------------------------
def show_file_info(path):
    try:
        audio = AudioSegment.from_file(path)
        duration = round(len(audio) / 1000, 2)
        status_label.config(text=f"Selected: {path.split('/')[-1]} ({duration}s)")
    except Exception as e:
        status_label.config(text="Error reading audio file.")

# -----------------------------
# Layout with Frames
# -----------------------------
top_frame = tk.Frame(root, bg=PRIMARY_BG)
top_frame.pack(pady=10)

tk.Label(top_frame, text="Select Audio File (.wav):", bg=PRIMARY_BG, fg=TEXT_FG,
         font=('Arial', 10)).grid(row=0, column=0, sticky='w')
entry = tk.Entry(top_frame, textvariable=audio_path_var, width=60)
entry.grid(row=1, column=0, padx=5)
entry.bind("<FocusIn>", lambda e: entry.config(bg="#e6f7ff"))
entry.bind("<FocusOut>", lambda e: entry.config(bg="white"))

browse_button = ttk.Button(top_frame, text="Browse", command=lambda: (
    audio_path_var.set(filedialog.askopenfilename(filetypes=[('WAV files', '*.wav')])),
    show_file_info(audio_path_var.get())
))
browse_button.grid(row=1, column=1, padx=5)

process_button = ttk.Button(
    root,
    text="Process Audio",
    command=lambda: threading.Thread(target=process_audio).start(),
    state=tk.DISABLED
)
process_button.pack(pady=10)

# -----------------------------
# Section Headers
# -----------------------------
def section_label(text):
    return tk.Label(root, text=text, bg=HEADER_BG, fg="white",
                    font=('Arial', 11, 'bold'))

section_label("Transcription:").pack(fill='x', pady=(20, 0))
transcription_text = scrolledtext.ScrolledText(root, width=95, height=6, bg=TEXT_BG, fg=TEXT_FG)
transcription_text.pack()

section_label("Toxicity Check:").pack(fill='x', pady=(20, 0))
toxicity_text = scrolledtext.ScrolledText(root, width=95, height=4, bg=TEXT_BG, fg=TEXT_FG)
toxicity_text.pack()

section_label("Paraphrased Text:").pack(fill='x', pady=(20, 0))
paraphrase_text_box = scrolledtext.ScrolledText(root, width=95, height=10, bg=TEXT_BG, fg=TEXT_FG)
paraphrase_text_box.pack()

status_label = tk.Label(root, text="Loading models, please wait...", fg=HEADER_BG, bg=PRIMARY_BG,
                        font=('Arial', 10, 'italic'))
status_label.pack(pady=10)

crash_label = tk.Label(root, text="", fg=ERROR_FG, bg=PRIMARY_BG, font=('Arial', 10))
crash_label.pack()

# -----------------------------
# Background Tasks
# -----------------------------
def load_models():
    try:
        init_models()
        root.after(0, lambda: status_label.config(text="Models loaded. Ready!"))
        root.after(0, lambda: process_button.config(state=tk.NORMAL))
    except Exception as e:
        err_msg = str(e)
        traceback.print_exc()
        root.after(0, lambda msg=err_msg: status_label.config(text="Model loading failed."))
        root.after(0, lambda msg=err_msg: crash_label.config(text=f"Error: {msg}"))

def process_audio():
    file_path = audio_path_var.get()
    if not file_path or not file_path.lower().endswith(".wav"):
        root.after(0, lambda: messagebox.showerror("Error", "Please select a valid .wav audio file."))
        return

    root.after(0, lambda: process_button.config(state=tk.DISABLED))
    root.after(0, lambda: status_label.config(text="Processing audio..."))

    root.after(0, lambda: transcription_text.delete("1.0", tk.END))
    root.after(0, lambda: toxicity_text.delete("1.0", tk.END))
    root.after(0, lambda: paraphrase_text_box.delete("1.0", tk.END))

    try:
        transcription = transcribe_audio(file_path)
        root.after(0, lambda: transcription_text.insert(tk.END, transcription))

        toxicity_result = check_toxicity(transcription)
        formatted_toxicity = "\n".join([f"{label}: {score}" for label, score in toxicity_result.items()])
        root.after(0, lambda: toxicity_text.insert(tk.END, formatted_toxicity))

        root.after(0, lambda: paraphrase_text_box.insert(tk.END, transcription))
        root.after(0, lambda: status_label.config(text="Done!"))
    except Exception as e:
        err_msg = str(e)
        traceback.print_exc()
        root.after(0, lambda msg=err_msg: messagebox.showerror("Processing Error", msg))
        root.after(0, lambda msg=err_msg: crash_label.config(text=f"Error: {msg}"))
    finally:
        root.after(0, lambda: process_button.config(state=tk.NORMAL))

# -----------------------------
# Start model loading thread
# -----------------------------
threading.Thread(target=load_models, daemon=True).start()

# -----------------------------
# Run the Tkinter main loop
# -----------------------------
root.mainloop()

