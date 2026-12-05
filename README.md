# Genesis ESTT (Emotional Speech-to-Text)

An open-source, offline-first Python repository that transcribes audio files and automatically classifies the emotional tone of the speaker segment-by-segment. 

It combines OpenAI's **Whisper** for robust speech transcription with a fine-tuned **Wav2Vec2** model for Speech Emotion Recognition (SER), outputting both structured JSON data and formatted SRT subtitle files with emotion tags.

---

## 🚀 Installation & Setup

### 1. Prerequisites
- **Python 3.10+**
- A CPU or dedicated GPU (NVIDIA CUDA supported natively for fast inference).

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run Pipeline Tests
Run the test script to verify that Whisper and Wav2Vec2 packages load and run successfully on your system:
```bash
python test_estt.py
```
*(This will automatically download the Whisper `tiny` model (~39MB) and the Wav2Vec2 emotion classifier model (~360MB) on first run).*

---

## 🛠️ Usage

### Command Line Interface
To transcribe and analyze any audio file:
```bash
python transcribe_emotion.py <path_to_audio_file> [output_base_path]
```

### Python API Integration
You can import the module directly into your local agent or desktop assistant workflows:
```python
from transcribe_emotion import transcribe_with_emotion

# Transcribe and classify
results = transcribe_with_emotion("speech.wav", whisper_model_name="base")

# Print the annotated segments
for segment in results["segments"]:
    print(f"[{segment['start']}s - {segment['end']}s] [{segment['emotion'].upper()}] {segment['text']}")
```

---

## 📁 Output File Formats

Running the transcriber generates two output files in the directory of the source audio:

### 1. JSON Transcript (`*_estt.json`)
Saves a complete structured JSON list of segments, with text, timestamp offsets, and emotion classifications:
```json
{
  "text": "Hello, it is great to meet you!",
  "language": "en",
  "segments": [
    {
      "id": 0,
      "start": 0.0,
      "end": 2.5,
      "text": "Hello, it is great to meet you!",
      "emotion": "happy",
      "confidence": 0.94
    }
  ]
}
```

### 2. SRT Subtitles (`*_estt.srt`)
Generates standard media subtitles containing the detected emotion tags embedded in the text:
```text
1
00:00:00,000 --> 00:00:02,500
[HAPPY] Hello, it is great to meet you!
```

## License & Trademarks

Copyright © 2026 **Coraje187** / **Genesis Grid Labs** ([genesisgridlabs.xyz](https://genesisgridlabs.xyz))

This project is open-source software licensed under the [Apache License 2.0](LICENSE).

**"Genesis ESTT"** and **"Genesis Grid Labs"** are project names and marks owned by Coraje187 / Genesis Grid Labs. You are free to fork, modify, and redistribute the source code under the terms of the Apache-2.0 license, provided you retain the NOTICE file and do not use the Genesis Grid names, logos, or branding to endorse or represent derivative forks without prior written permission.
