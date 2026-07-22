import os
import wave
import struct
import math
import json
from transcribe_emotion import transcribe_with_emotion

def generate_test_wav(filepath, duration=2.5, sample_rate=16000):
    print(f"Generating synthetic test wave file: {filepath}...")
    # Generates a 2.5 second A4 (440Hz) sine wave in 16-bit PCM mono format
    with wave.open(filepath, 'wb') as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2) # 2 bytes per sample (16-bit)
        wav_file.setframerate(sample_rate)
        
        num_samples = int(duration * sample_rate)
        for i in range(num_samples):
            t = float(i) / sample_rate
            # 440Hz sine wave
            value = int(16384.0 * math.sin(2.0 * math.pi * 440.0 * t))
            data = struct.pack('<h', value)
            wav_file.writeframesraw(data)
    print("Test wave generated.")

def run_tests():
    print("==================================================")
    print("RUNNING GENESIS ESTT DUAL PIPELINE TESTS")
    print("==================================================")
    
    test_audio = "temp_test_audio.wav"
    try:
        # 1. Generate synthetic test audio
        generate_test_wav(test_audio)
        
        # 2. Run transcription & classification
        # We use Whisper 'tiny' model here for fast CPU testing (only 39MB download)
        print("\nExecuting transcription and emotion classification...")
        results = transcribe_with_emotion(test_audio, whisper_model_name="tiny")
        
        # 3. Print result metadata
        print("\nResult Structure:")
        print(json.dumps(results, indent=2))
        
        # 4. Assertions
        assert "segments" in results, "Test failed: JSON results do not contain 'segments'"
        assert isinstance(results["segments"], list), "Test failed: 'segments' is not a list"
        
        print("\n==================================================")
        print("GENESIS ESTT PIPELINE COMPLETED SUCCESSFULLY!")
        print("==================================================")
    except Exception as e:
        print(f"\nTest failed with error: {e}")
        raise e
    finally:
        # Cleanup test wave file
        if os.path.exists(test_audio):
            try:
                os.remove(test_audio)
                print(f"Cleaned up temporary test file: {test_audio}")
            except Exception:
                pass

if __name__ == "__main__":
    run_tests()
