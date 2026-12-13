import subprocess
from faster_whisper import WhisperModel

VIDEO_IN = r"C:\Users\pravi\AppData\LocalLow\iTop Screen Recorder\Videos\20261212_193202_ALTERED.mp4"
VIDEO_OUT = r"C:\Users\pravi\AppData\LocalLow\iTop Screen Recorder\Videos\20261212_193202_CLEAN.mp4"

# Add any first/last names or phonetic spellings to silence (lowercase)
WORDS_TO_HIDE = {"krishna", "yantraama", "johnny", "ferdinandis", "bipin", "vishnu"}
PAD_SEC = 0.15  # extra buffer before/after each name

model = WhisperModel("base", device="cuda", compute_type="int8")
segments, _ = model.transcribe(VIDEO_IN, word_timestamps=True)

mute_windows = []
for seg in segments:
    for w in seg.words:
        clean_word = "".join(c for c in w.word.lower() if c.isalnum())
        if clean_word in WORDS_TO_HIDE:
            start = max(0.0, w.start - PAD_SEC)
            end = w.end + PAD_SEC
            mute_windows.append((start, end))
            print(f"Found '{w.word.strip()}' at {start:.2f}s - {end:.2f}s")

if not mute_windows:
    print("No target names detected. Ready to upload original file.")
else:
    # Build FFmpeg volume filter to mute exact timestamps without touching video quality
    vol_expr = "+".join([f"between(t,{s:.2f},{e:.2f})" for s, e in mute_windows])
    audio_filter = f"volume=enable='{vol_expr}':volume=0"

    cmd = [
        "ffmpeg", "-y", "-i", VIDEO_IN,
        "-af", audio_filter,
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
        VIDEO_OUT
    ]
    subprocess.run(cmd, check=True)
    print("Clean video saved to:", VIDEO_OUT)