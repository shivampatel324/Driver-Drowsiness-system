import winsound
import wave
import struct
import math

def create_beep_wav(filename, frequency=800, duration=1.0, volume=0.5):
    """Create a simple beep WAV file"""
    sample_rate = 44100
    num_samples = int(sample_rate * duration)

    # Create sine wave
    samples = []
    for i in range(num_samples):
        sample = volume * math.sin(2 * math.pi * frequency * i / sample_rate)
        samples.append(int(sample * 32767))

    # Write WAV file
    with wave.open(filename, 'wb') as wav_file:
        wav_file.setnchannels(1)  # Mono
        wav_file.setsampwidth(2)  # 16-bit
        wav_file.setframerate(sample_rate)

        # Pack samples as binary data
        for sample in samples:
            wav_file.writeframes(struct.pack('<h', sample))

    print(f"Created {filename}")

if __name__ == "__main__":
    # Create alarm sound (louder, higher pitch)
    create_beep_wav("alarm.wav", frequency=800, duration=0.5, volume=0.8)

    # Create warning sound (softer, lower pitch)
    create_beep_wav("warning.wav", frequency=600, duration=0.3, volume=0.5)

    print("\nAudio files created!")
    print("You can also use any WAV files you prefer by replacing alarm.wav and warning.wav")
    print("The system will fall back to system beeps if audio files are not found.")