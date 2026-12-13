[github_project_readme.md](https://github.com/user-attachments/files/36272325/github_project_readme.md)
# Local AI & Python Video Post-Production Pipeline

An end-to-end, 100% local video post-production and metadata automation workflow built with **Python**, **FFmpeg**, **Faster-Whisper**, **Auto-Editor**, and **Ollama (Qwen 3.5 4B)**. 

This pipeline takes a raw, unedited 1-hour screen recording and automatically removes dead air, transcribes spoken audio with word-level timestamps on an NVIDIA GPU, censors sensitive names without video re-encoding, and generates structured chapters and YouTube metadata using a local LLM.

---

## Architecture & Workflow Overview

```text
[Raw Screen Recording (.mp4)]
        │
        ▼  1. Silence Removal (auto-editor)
[Trimmed Video (_ALTERED.mp4)]
        │
        ▼  2. GPU Speech-to-Text (faster-whisper + CUDA 12)
[Timestamped Transcript (video_transcript.txt)]
        │
        ├───────────────────────────────────────────┐
        ▼  3a. Local LLM Analysis (Ollama / Qwen)   ▼  3b. Auto-Censorship (Python + FFmpeg)
[Chapters & Metadata (video_summary.txt)]   [Privacy-Cleaned Video (_CLEAN.mp4)]
```

---

## Hardware & Environment Specifications

* **OS:** Windows 10 / 11
* **GPU:** NVIDIA GeForce GTX 1650 (4 GB VRAM, CUDA 12)
* **Python:** Python 3.11
* **Local LLM Runtime:** Ollama (`huihui_ai/qwen3.5-abliterated:4B`)
* **Media Engine:** FFmpeg (Gyan.dev full build)

---

## Prerequisites & Installation

### 1. Install System Dependencies (FFmpeg & Ollama)
Install FFmpeg via Windows Package Manager (`winget`) and ensure Ollama is installed with your preferred local model pulled:

```cmd
winget install Gyan.FFmpeg
ollama pull huihui_ai/qwen3.5-abliterated:4B
```

### 2. Install Python Libraries & CUDA 12 Runtime DLLs
Install `auto-editor` for waveform-based silence cutting, `faster-whisper` for speech-to-text, and NVIDIA's pip runtime packages (`cublas` and `cudnn`) so CTranslate2 can run on the GTX 1650 GPU:

```cmd
pip install auto-editor faster-whisper nvidia-cublas-cu12 nvidia-cudnn-cu12
```

---

## Step-by-Step Pipeline Execution

### Step 1: Automated Silence & Dead-Air Removal
Raw screen recordings often contain long pauses while typing, thinking, or switching windows. `auto-editor` analyzes the audio waveform and trims silent segments while keeping a `0.2s` natural margin around speech.

```cmd
auto-editor "C:\Path\To\Raw_Recording.mp4" --margin 0.2s
```

* **Result:** Reduced a `~60-minute` raw recording down to `~49 minutes` (`_ALTERED.mp4`) by cutting 732 silent gaps automatically.
* **GPU Acceleration Tip:** Append `--video-codec h264_nvenc` to offload H.264 encoding to the NVIDIA NVENC hardware encoder.

---

### Step 2: GPU-Accelerated Speech-to-Text (`transcribe.py`)
Because local LLMs cannot ingest raw `.mp4` video streams directly, we extract spoken dialogue into a `[MM:SS]` timestamped transcript using `faster-whisper` (`base` model with `int8` quantization to fit comfortably within 4 GB VRAM).

```python
from faster_whisper import WhisperModel

video_path = r"C:\Path\To\20261212_193202_ALTERED.mp4"
output_txt = r"C:\Path\To\video_transcript.txt"

# int8 compute type keeps VRAM usage low on 4 GB GPUs
model = WhisperModel("base", device="cuda", compute_type="int8")
segments, info = model.transcribe(video_path, beam_size=5)

with open(output_txt, "w", encoding="utf-8") as f:
    for seg in segments:
        mins, secs = divmod(int(seg.start), 60)
        f.write(f"[{mins:02d}:{secs:02d}] {seg.text.strip()}\n")

print("Done! Saved to:", output_txt)
```

**Running with Windows CUDA DLL Path Injection:**
```cmd
set "PY_NVIDIA=C:\Users\%USERNAME%\AppData\Local\Programs\Python\Python311\Lib\site-packages\nvidia"
set "PATH=%PY_NVIDIA%\cublas\bin;%PY_NVIDIA%\cudnn\bin;%PATH%"
python transcribe.py
```

---

### Step 3: Automated Name Censorship (`censor_names.py`)
To protect workplace privacy, this script runs `faster-whisper` with `word_timestamps=True` to pinpoint the exact start and end seconds of sensitive names (including phonetic transcription variants). It then passes those timestamps to FFmpeg's `volume` filter to mute the audio while copying the video stream losslessly (`-c:v copy`)—achieving ~18x real-time processing speed with zero quality loss.

```python
import subprocess
from faster_whisper import WhisperModel

VIDEO_IN = r"C:\Path\To\20261212_193202_ALTERED.mp4"
VIDEO_OUT = r"C:\Path\To\20261212_193202_CLEAN.mp4"

# Target words/names to mute (lowercase, alphanumeric)
WORDS_TO_HIDE = {"manager_name", "vp_name", "colleague_name"}
PAD_SEC = 0.15  # Safety buffer before and after each word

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

if mute_windows:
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
```

---

### Step 4: Local LLM Content Analysis & Chapter Generation (Ollama)
With the full video converted into structured text (`video_transcript.txt`), we pipe the transcript into our local **Qwen 3.5 4B** model via PowerShell and Ollama to extract:
1. Core themes and technical concepts covered
2. Exact YouTube chapter timestamps (`MM:SS - Title`)
3. A structured summary for generating SEO titles, descriptions, and tags

```cmd
powershell -Command "$t = Get-Content 'C:\Path\To\video_transcript.txt' -Raw; $p = 'Analyze this timestamped video transcript. List: 1) Main topic, 2) Key tools/concepts covered, 3) Exact chapter timestamps (MM:SS - Title), and 4) A detailed summary I can paste to generate a YouTube title, description, and tags.' + \"`n`n\" + $t; $p | ollama run huihui_ai/qwen3.5-abliterated:4B | Tee-Object -FilePath 'C:\Path\To\video_summary.txt'"
```

#### Fast Timestamp Lookup (Regex Search)
To locate specific stories or keywords inside a 50-minute transcript in under a second without re-running the LLM:

```cmd
powershell -Command "Select-String -Path 'C:\Path\To\video_transcript.txt' -Pattern 'MIDC|Wireshark|IPLMS' -Context 2,2"
```

---

## Key Engineering Takeaways

* **Right Tool for the Job:** Deterministic media tools (`auto-editor`, `FFmpeg`) handle gigabytes of frames and audio waveforms rapidly without hallucinating timestamps, while the local LLM (`Ollama`) focuses strictly on semantic reasoning over clean text.
* **Lossless Stream Copying (`-c:v copy`):** Muting audio segments via FFmpeg filter graphs without re-encoding video frames cuts processing time on a 50-minute 720p/1080p file down to ~2.5 minutes (`524 fps`).
* **VRAM Optimization:** Using `int8` quantization in `faster-whisper` alongside a 4B parameter model in Ollama keeps peak GPU memory well below 4 GB.

---

## Future Roadmap
- [ ] Unify Steps 1–4 into a single CLI wrapper script (`pipeline.py`)
- [ ] Add automated 9:16 vertical YouTube Shorts slicing with burned-in `.srt` captions
- [ ] Integrate Telegram Bot triggers for hands-free remote processing
