import os
import sys
import json
import numpy as np
import soundfile as sf
import whisper
from transformers import pipeline

def transcribe_with_emotion(audio_path, whisper_model_name="base", emotion_model_name="superb/wav2vec2-base-superb-er", device=None):
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    # Set compute device (CUDA GPU if available, else CPU)
    if device is None:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using compute device: {device}")

    # 1. Load models
    print("Loading Whisper model...")
    whisper_model = whisper.load_model(whisper_model_name, device=device)
    
    print(f"Loading speech emotion recognition model: {emotion_model_name}...")
    # Hugging Face pipeline manages audio preprocessing automatically
    device_id = 0 if device == "cuda" else -1
    emotion_classifier = pipeline("audio-classification", model=emotion_model_name, device=device_id)

    # 2. Load audio array for slicing
    print("Reading audio file structure...")
    audio_data, samplerate = sf.read(audio_path)
    
    # If stereo, convert to mono by averaging channels
    if len(audio_data.shape) > 1:
        print("Converting stereo audio to mono...")
        audio_data = audio_data.mean(axis=1)

    # 3. Transcribe audio to get text and timestamps
    print("Transcribing speech with Whisper...")
    whisper_result = whisper_model.transcribe(audio_path)
    
    annotated_segments = []
    
    # 4. Classify emotion of each transcribed segment
    print("Classifying emotional tone of segments...")
    for idx, segment in enumerate(whisper_result.get("segments", [])):
        start = segment["start"]
        end = segment["end"]
        text = segment["text"].strip()
        
        # Calculate samples slice indices
        start_sample = int(start * samplerate)
        end_sample = int(end * samplerate)
        sliced_audio = audio_data[start_sample:end_sample]
        
        # Skip classification for very short segments (e.g. less than 0.2s)
        duration = end - start
        if duration < 0.2 or len(sliced_audio) == 0:
            emotion = "neutral"
            score = 1.0
        else:
            try:
                # Pass raw numpy array and samplerate directly to the pipeline
                classification = emotion_classifier({"raw": sliced_audio, "sampling_rate": samplerate})
                emotion = classification[0]["label"]
                score = classification[0]["score"]
            except Exception as e:
                print(f"Warning: Failed to classify segment {idx} ({start}s - {end}s): {e}", file=sys.stderr)
                emotion = "neutral"
                score = 0.0
        
        annotated_segments.append({
            "id": segment["id"],
            "start": start,
            "end": end,
            "text": text,
            "emotion": emotion,
            "confidence": round(score, 3)
        })
        
        print(f"[{start:05.2f}s - {end:05.2f}s] [{emotion.upper()} (conf: {score:.2f})] {text}")

    output_data = {
        "text": whisper_result.get("text", "").strip(),
        "language": whisper_result.get("language", "en"),
        "segments": annotated_segments
    }
    
    return output_data

def format_timestamp(seconds):
    # Formats seconds to SRT subtitle format: HH:MM:SS,mmm
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    milliseconds = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{milliseconds:03d}"

def save_to_srt(data, output_path):
    # Save the output annotated segments into standard SRT file format
    with open(output_path, "w", encoding="utf-8") as f:
        for idx, segment in enumerate(data["segments"]):
            start_str = format_timestamp(segment["start"])
            end_str = format_timestamp(segment["end"])
            # Format: [Emotion] Text content
            f.write(f"{idx + 1}\n")
            f.write(f"{start_str} --> {end_str}\n")
            f.write(f"[{segment['emotion'].upper()}] {segment['text']}\n\n")

def main():
    if len(sys.argv) < 2:
        print("Usage: python transcribe_emotion.py <path_to_audio_file> [output_base_path]")
        sys.exit(1)
        
    audio_path = sys.argv[1]
    
    if len(sys.argv) >= 3:
        output_base = sys.argv[2]
    else:
        # Default output name shares same base as input file
        output_base = os.path.splitext(audio_path)[0]
        
    try:
        results = transcribe_with_emotion(audio_path)
        
        # Save JSON output
        json_path = output_base + "_estt.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"Saved JSON transcript to {json_path}")
        
        # Save SRT output
        srt_path = output_base + "_estt.srt"
        save_to_srt(results, srt_path)
        print(f"Saved SRT subtitle file to {srt_path}")
        
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
