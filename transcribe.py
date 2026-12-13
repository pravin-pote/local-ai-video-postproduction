from faster_whisper import WhisperModel

video_path = r"C:\Users\pravi\AppData\LocalLow\iTop Screen Recorder\Videos\20261212_193202_ALTERED.mp4"
output_txt = r"C:\Users\pravi\OneDrive\Desktop\video_transcript.txt"

# Use CPU with int8 so it skips missing CUDA 12 DLLs
model = WhisperModel("base", device="cpu", compute_type="int8")
segments, info = model.transcribe(video_path, beam_size=5)

with open(output_txt, "w", encoding="utf-8") as f:
    for seg in segments:
        mins, secs = divmod(int(seg.start), 60)
        f.write(f"[{mins:02d}:{secs:02d}] {seg.text.strip()}\n")

print("Done! Saved to:", output_txt)