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
import torch


class AudioProcessor:
    """Handle audio preprocessing, augmentation, and format conversion"""
    
    def __init__(self, target_sr: int = 48000, min_duration_minutes: int = 10):
        self.target_sr = target_sr
        self.min_duration_seconds = min_duration_minutes * 60
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Try to load Demucs for vocal separation
        self.demucs_model = None
        try:
            from demucs.pretrained import get_model
            from demucs.apply import apply_model
            self.demucs_model = get_model('htdemucs')
            self.demucs_apply = apply_model
            print("✓ Demucs vocal separation enabled for preprocessing")
        except Exception as e:
            print(f"⚠ Demucs not available for preprocessing: {e}")
    
    def _crossfade_concat(self, a: np.ndarray, b: np.ndarray, fade_samples: int) -> np.ndarray:
        """
        Concatenate two mono signals with linear crossfade.
        """
        if fade_samples <= 0:
            return np.concatenate([a, b])
        fade_samples = min(fade_samples, len(a), len(b))
        fade_out = np.linspace(1.0, 0.0, fade_samples, dtype=a.dtype)
        fade_in = np.linspace(0.0, 1.0, fade_samples, dtype=a.dtype)
        cross = a[-fade_samples:] * fade_out + b[:fade_samples] * fade_in
        return np.concatenate([a[:-fade_samples], cross, b[fade_samples:]])
    
    def _separate_vocals_demucs(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """
        Separate vocals from background music using Demucs
        
        Args:
            audio: Input audio (mono)
            sr: Sample rate
            
        Returns:
            Vocal-only audio
        """
        if self.demucs_model is None:
            print("  ⚠ Demucs not available, skipping vocal separation")
            return audio
        
        try:
            import torchaudio
            
            # Convert to stereo for Demucs (duplicate mono channel)
            audio_stereo = np.stack([audio, audio])
            audio_torch = torch.from_numpy(audio_stereo).float().unsqueeze(0)
            
            # Resample to 44.1kHz if needed (Demucs expects 44.1kHz)
            if sr != 44100:
                resampler = torchaudio.transforms.Resample(sr, 44100)
                audio_torch = resampler(audio_torch)
            
            # Apply Demucs
            with torch.no_grad():
                sources = self.demucs_apply(self.demucs_model, audio_torch.to(self.device), device=self.device)
            
            # Extract vocals (index 3 in htdemucs: drums=0, bass=1, other=2, vocals=3)
            vocals_stereo = sources[0, 3].cpu().numpy()
            
            # Convert back to mono (average channels)
            vocals_mono = np.mean(vocals_stereo, axis=0)
            
            # Resample back to target SR if needed
            if sr != 44100:
                vocals_mono = librosa.resample(vocals_mono, orig_sr=44100, target_sr=sr)
            
            print("  ✓ Vocals separated from background music")
            return vocals_mono
        
        except Exception as e:
            print(f"  ⚠ Vocal separation failed: {e}")
            return audio
        
    def convert_to_wav(self, input_path: str, output_path: str, ffmpeg_path: str = None, use_loudnorm: bool = False) -> bool:
        """
        Convert any audio format to WAV using ffmpeg
        
        Args:
            input_path: Path to input audio file
            output_path: Path to output WAV file
            ffmpeg_path: Optional explicit ffmpeg path
            use_loudnorm: Apply loudness normalization (can degrade quality if too aggressive)
            
        Returns:
            True if successful
        """
        try:
            ffmpeg = ffmpeg_path or "ffmpeg"
            
            # Build command: convert to 48kHz stereo WAV (stereo for vocal separation)
            cmd = [
                ffmpeg,
                "-i", input_path,
                "-ar", str(self.target_sr),
                "-ac", "2",  # stereo (needed for Demucs)
                "-y",  # overwrite
            ]
            
            # Add loudness normalization if requested (optional, can affect quality)
            if use_loudnorm:
                cmd.insert(-1, "-af")
                cmd.insert(-1, "loudnorm=I=-16:TP=-1.5:LRA=11")
            
            cmd.append(output_path)
            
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
        (with crossfades to avoid clicks). Guarantees length >= min_duration_seconds.
        
        Args:
            audio: Audio data (mono)
            sr: Sample rate
            
        Returns:
            Augmented audio data
        """
        current_duration = len(audio) / sr
        target_samples = int(self.min_duration_seconds * sr)
        
        if current_duration == 0:
            raise ValueError("Input audio is empty after preprocessing.")
        
        if current_duration >= self.min_duration_seconds:
            print(f"  Audio duration {current_duration:.1f}s is sufficient")
            return audio
        
        # Use up to 50ms crossfade, but not more than 1/4 of segment
        fade_samples = min(int(0.05 * sr), max(0, len(audio) // 4))
        if fade_samples == 0:
            print("  Warning: segment too short for crossfade; concatenating without fades.")
        
        print(f"  Audio is {current_duration:.1f}s, repeating with crossfade "
              f"({fade_samples/sr:.3f}s) until >= {self.min_duration_seconds}s")
        
        augmented = audio.copy()
        # Keep concatenating until we reach/exceed target length
        while len(augmented) < target_samples:
            augmented = self._crossfade_concat(augmented, audio, fade_samples)
        
        # Trim to exact target length
        augmented = augmented[:target_samples]
        final_duration = len(augmented) / sr
        print(f"  ✓ Augmented duration: {final_duration:.1f}s (target: {self.min_duration_seconds}s)")
        
        return augmented
    
    def process_training_file(
        self, 
        input_path: str, 
        output_dir: str,
        ffmpeg_path: Optional[str] = None,
        make_stereo: bool = True,  # True for downstream vocal separation compatibility
        separate_vocals: bool = True  # Separate vocals to improve training quality
    ) -> Tuple[bool, str]:
        """
        Complete preprocessing pipeline for a training file
        
        Args:
            input_path: Path to input audio file
            output_dir: Directory to save processed file
            ffmpeg_path: Optional explicit ffmpeg path
            make_stereo: Save as stereo for vocal separation models
            separate_vocals: Apply vocal separation to remove background music
            
        Returns:
            Tuple of (success, output_file_path)
        """
        try:
            os.makedirs(output_dir, exist_ok=True)
            
            input_file = Path(input_path)
            temp_wav = os.path.join(output_dir, f"temp_{input_file.stem}.wav")
            output_wav = os.path.join(output_dir, f"{input_file.stem}_processed.wav")
            
            print(f"\n{'='*60}")
            print(f"Processing: {input_file.name}")
            print(f"{'='*60}")
            
            # Step 1: Convert to WAV if needed (stereo for vocal separation)
            if input_file.suffix.lower() != '.wav':
                print("Step 1: Converting to WAV (stereo)...")
                if not self.convert_to_wav(input_path, temp_wav, ffmpeg_path, use_loudnorm=False):
                    # Fallback to librosa
                    print("  FFmpeg failed, using librosa fallback...")
                    audio, sr = librosa.load(input_path, sr=self.target_sr, mono=True)
                    # Convert to stereo
                    audio_stereo = np.stack([audio, audio])
                    sf.write(temp_wav, audio_stereo.T, sr)
                input_path = temp_wav
            else:
                print("Step 1: Already WAV format")
            
            # Step 2: Separate vocals if enabled and model available
            if separate_vocals and self.demucs_model is not None:
                print("\nStep 2: Separating vocals from background music...")
                # Load as stereo
                audio_stereo, sr = librosa.load(input_path, sr=self.target_sr, mono=False)
                if audio_stereo.ndim == 1:
                    # If still mono, duplicate to stereo
                    audio_stereo = np.stack([audio_stereo, audio_stereo])
                
                # Average to mono for processing
                audio_mono = np.mean(audio_stereo, axis=0)
                
                # Separate vocals
                audio_mono = self._separate_vocals_demucs(audio_mono, int(sr))
                audio = audio_mono
            else:
                print("\nStep 2: Loading audio (vocal separation disabled)...")
                # Load and preprocess
                audio, sr = self.load_and_preprocess(input_path)
            
            # Step 3: Basic preprocessing
            print("\nStep 3: Applying preprocessing...")
            # Remove silence at start/end
            audio, _ = librosa.effects.trim(audio, top_db=30)
            # Normalize amplitude
            audio = librosa.util.normalize(audio)
            print("  ✓ Trimmed silence and normalized")
            
            # Step 4: Augment if too short
            print("\nStep 4: Checking duration and augmenting if needed...")
            audio = self.augment_short_audio(audio, int(sr))
            
            # Step 5: Save processed audio (optionally upmix to stereo)
            print("\nStep 5: Saving processed audio...")
            if make_stereo:
                # Duplicate mono to stereo for downstream compatibility
                audio_to_save = np.column_stack([audio, audio])
            else:
                audio_to_save = audio
            
            sf.write(output_wav, audio_to_save, int(sr))
            final_duration = len(audio) / sr
            print(f"  ✓ Saved: {output_wav}")
            print(f"  ✓ Final duration: {final_duration:.1f}s")
            print(f"  ✓ Channels: {'stereo' if make_stereo else 'mono'}")
            
            # Clean up temp file
            if os.path.exists(temp_wav) and temp_wav != input_path:
                os.remove(temp_wav)
            
            print(f"\n{'='*60}")
            print(f"✓ Processing completed: {input_file.name}")
            print(f"{'='*60}\n")
            
            return True, output_wav
            
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"\n✗ Processing failed: {e}\n")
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
            if f.is_file() and f.suffix.lower() in audio_extensions
        ]
        
        print(f"\n{'='*60}")
        print(f"BATCH PROCESSING: {len(audio_files)} audio file(s) found")
        print(f"Directory: {input_dir}")
        print(f"{'='*60}\n")
        
        for i, audio_file in enumerate(audio_files, 1):
            print(f"[{i}/{len(audio_files)}] {audio_file.name}")
            
            success, result = self.process_training_file(
                str(audio_file),
                output_dir,
                ffmpeg_path,
                make_stereo=True,  # Stereo for vocal separation compatibility
                separate_vocals=True  # Enable vocal separation for better quality
            )
            
            if success:
                processed_files.append(result)
            else:
                print(f"✗ Failed: {audio_file.name} - {result}")
        
        print(f"\n{'='*60}")
        print(f"✓ Batch processing completed: {len(processed_files)}/{len(audio_files)} successful")
        print(f"{'='*60}\n")
        
        return processed_files
