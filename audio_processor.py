"""
Audio preprocessing and augmentation utilities for voice training
"""
import os
import numpy as np
import librosa
import soundfile as sf
from pathlib import Path
from typing import Tuple, Optional
import subprocess


class AudioProcessor:
    """Handle audio preprocessing, augmentation, and format conversion"""
    
    def __init__(self, target_sr: int = 48000, min_duration_minutes: int = 10):
        self.target_sr = target_sr
        self.min_duration_seconds = min_duration_minutes * 60
        
    def convert_to_wav(self, input_path: str, output_path: str, ffmpeg_path: str = None) -> bool:
        """
        Convert any audio format to WAV using ffmpeg
        
        Args:
            input_path: Path to input audio file
            output_path: Path to output WAV file
            ffmpeg_path: Optional explicit ffmpeg path
            
        Returns:
            True if successful
        """
        try:
            ffmpeg = ffmpeg_path or "ffmpeg"
            
            # Convert to 48kHz mono WAV with normalization
            cmd = [
                ffmpeg,
                "-i", input_path,
                "-ar", str(self.target_sr),
                "-ac", "1",  # mono
                "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",  # loudness normalization
                "-y",  # overwrite
                output_path
            ]
            
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=300
            )
            
            return result.returncode == 0
            
        except Exception as e:
            print(f"FFmpeg conversion failed: {e}")
            return False
    
    def load_and_preprocess(self, audio_path: str) -> Tuple[np.ndarray, int]:
        """
        Load audio file and apply basic preprocessing
        
        Returns:
            Tuple of (audio_data, sample_rate)
        """
        try:
            # Load audio
            audio, sr = librosa.load(audio_path, sr=self.target_sr, mono=True)
            
            # Remove silence at start/end
            audio, _ = librosa.effects.trim(audio, top_db=30)
            
            # Normalize amplitude
            audio = librosa.util.normalize(audio)
            
            return audio, sr
            
        except Exception as e:
            print(f"Failed to load audio: {e}")
            raise
    
    def augment_short_audio(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """
        If audio is shorter than minimum duration, repeat it to meet minimum
        
        Args:
            audio: Audio data
            sr: Sample rate
            
        Returns:
            Augmented audio data
        """
        current_duration = len(audio) / sr
        
        if current_duration >= self.min_duration_seconds:
            print(f"Audio duration {current_duration:.1f}s is sufficient")
            return audio
        
        # Calculate how many repetitions needed
        repetitions_needed = int(np.ceil(self.min_duration_seconds / current_duration))
        
        print(f"Audio is {current_duration:.1f}s, repeating {repetitions_needed}x to reach {self.min_duration_seconds}s")
        
        # Add small cross-fade between repetitions to avoid clicking
        fade_samples = int(0.1 * sr)  # 100ms fade
        
        augmented = audio.copy()
        
        for _ in range(repetitions_needed - 1):
            # Fade out end of current
            augmented[-fade_samples:] *= np.linspace(1, 0, fade_samples)
            
            # Fade in start of next repetition
            next_segment = audio.copy()
            next_segment[:fade_samples] *= np.linspace(0, 1, fade_samples)
            
            # Concatenate
            augmented = np.concatenate([
                augmented[:-fade_samples],
                augmented[-fade_samples:] + next_segment[:fade_samples],
                next_segment[fade_samples:]
            ])
        
        # Trim to exact duration
        target_samples = int(self.min_duration_seconds * sr)
        augmented = augmented[:target_samples]
        
        return augmented
    
    def process_training_file(
        self, 
        input_path: str, 
        output_dir: str,
        ffmpeg_path: Optional[str] = None
    ) -> Tuple[bool, str]:
        """
        Complete preprocessing pipeline for a training file
        
        Args:
            input_path: Path to input audio file
            output_dir: Directory to save processed file
            ffmpeg_path: Optional explicit ffmpeg path
            
        Returns:
            Tuple of (success, output_file_path)
        """
        try:
            os.makedirs(output_dir, exist_ok=True)
            
            input_file = Path(input_path)
            temp_wav = os.path.join(output_dir, f"temp_{input_file.stem}.wav")
            output_wav = os.path.join(output_dir, f"{input_file.stem}_processed.wav")
            
            # Step 1: Convert to WAV if needed
            if input_file.suffix.lower() != '.wav':
                print(f"Converting {input_file.name} to WAV...")
                if not self.convert_to_wav(input_path, temp_wav, ffmpeg_path):
                    # Fallback to librosa
                    audio, sr = librosa.load(input_path, sr=self.target_sr, mono=True)
                    sf.write(temp_wav, audio, sr)
                input_path = temp_wav
            
            # Step 2: Load and preprocess
            print(f"Preprocessing {input_file.name}...")
            audio, sr = self.load_and_preprocess(input_path)
            
            # Step 3: Augment if too short
            audio = self.augment_short_audio(audio, sr)
            
            # Step 4: Save processed audio
            sf.write(output_wav, audio, sr)
            print(f"Saved processed audio: {output_wav}")
            
            # Clean up temp file
            if os.path.exists(temp_wav) and temp_wav != input_path:
                os.remove(temp_wav)
            
            return True, output_wav
            
        except Exception as e:
            print(f"Processing failed: {e}")
            return False, str(e)
    
    def batch_process(
        self, 
        input_dir: str, 
        output_dir: str,
        ffmpeg_path: Optional[str] = None
    ) -> list:
        """
        Process all audio files in a directory
        
        Returns:
            List of successfully processed file paths
        """
        processed_files = []
        input_path = Path(input_dir)
        
        audio_extensions = ['.wav', '.mp3', '.flac', '.ogg', '.m4a', '.aac']
        audio_files = [
            f for f in input_path.glob('*') 
            if f.suffix.lower() in audio_extensions
        ]
        
        print(f"Found {len(audio_files)} audio files to process")
        
        for audio_file in audio_files:
            print(f"\n{'='*60}")
            print(f"Processing: {audio_file.name}")
            print(f"{'='*60}")
            
            success, result = self.process_training_file(
                str(audio_file),
                output_dir,
                ffmpeg_path
            )
            
            if success:
                processed_files.append(result)
                print(f"✓ Success: {audio_file.name}")
            else:
                print(f"✗ Failed: {audio_file.name} - {result}")
        
        return processed_files
