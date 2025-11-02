import os
import torch
import librosa
import soundfile as sf
import numpy as np
from pathlib import Path
from typing import Tuple, List
import json
import time
import subprocess
import tempfile

# Configure pydub to find ffmpeg
from pydub import AudioSegment
from pydub.utils import which
import platform

# Set ffmpeg path for pydub
FFMPEG_PATH = None
if platform.system() == 'Windows':
    # Common installation paths
    possible_paths = [
        r"C:\Users\oksk1\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-8.0-full_build\bin\ffmpeg.exe",
        r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
        r"C:\ffmpeg\bin\ffmpeg.exe"
    ]
    
    for ffmpeg_path in possible_paths:
        if os.path.exists(ffmpeg_path):
            FFMPEG_PATH = ffmpeg_path
            FFPROBE_PATH = ffmpeg_path.replace("ffmpeg.exe", "ffprobe.exe")
            
            # Set environment variable so pydub can find it
            os.environ["PATH"] = os.path.dirname(ffmpeg_path) + os.pathsep + os.environ.get("PATH", "")
            
            AudioSegment.converter = ffmpeg_path
            AudioSegment.ffmpeg = ffmpeg_path
            AudioSegment.ffprobe = FFPROBE_PATH
            print(f"FFmpeg found at: {ffmpeg_path}")
            print(f"FFprobe at: {FFPROBE_PATH}")
            break

class VoiceCloner:
    """
    Voice cloning model handler using RVC (Retrieval-based Voice Conversion)
    This is a simplified implementation - in production, you would integrate
    with actual RVC or So-VITS-SVC models from repositories like:
    - https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI
    - https://github.com/svc-develop-team/so-vits-svc
    """
    
    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.models = {}
        self.model_configs = {}
        
        # Load existing models
        self._load_existing_models()
    
    def _load_existing_models(self):
        """Load information about existing trained models"""
        config_file = os.path.join(self.model_dir, 'models_config.json')
        if os.path.exists(config_file):
            with open(config_file, 'r') as f:
                self.model_configs = json.load(f)
    
    def _load_audio_file(self, file_path: str, sr: int = 16000):
        """
        Load audio file with multiple fallback methods for m4a and other formats
        """
        try:
            # Try librosa first (works for most formats)
            audio, sample_rate = librosa.load(str(file_path), sr=sr)
            return audio, sample_rate
        except Exception as e1:
            print(f"  - librosa failed: {e1}")
            
            try:
                # Try soundfile (works for WAV, FLAC, OGG)
                audio, sample_rate = sf.read(str(file_path))
                if sample_rate != sr:
                    audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=sr)
                return audio, sr
            except Exception as e2:
                print(f"  - soundfile failed: {e2}")
                
                try:
                    # Try using pydub as fallback (handles m4a, aac, etc.)
                    print(f"  - Trying pydub for {file_path}")
                    
                    # Ensure AudioSegment has ffmpeg path
                    if hasattr(AudioSegment, 'converter') and AudioSegment.converter:
                        print(f"  - Using ffmpeg: {AudioSegment.converter}")
                    
                    audio_segment = AudioSegment.from_file(str(file_path), format="m4a")
                    
                    # Convert to numpy array
                    samples = np.array(audio_segment.get_array_of_samples(), dtype=np.float32)
                    
                    # Normalize
                    samples = samples / (2**15)  # 16-bit audio
                    
                    # Convert to mono if stereo
                    if audio_segment.channels == 2:
                        samples = samples.reshape((-1, 2)).mean(axis=1)
                    
                    # Resample if needed
                    original_sr = audio_segment.frame_rate
                    if original_sr != sr:
                        samples = librosa.resample(samples, orig_sr=original_sr, target_sr=sr)
                    
                    return samples, sr
                    
                except ImportError:
                    print("  - pydub not installed. Installing...")
                    raise Exception(f"Cannot load {file_path}. Please install ffmpeg or pydub")
                except Exception as e3:
                    print(f"  - pydub failed: {e3}")
                    raise Exception(f"Failed to load audio file with all methods: librosa ({e1}), soundfile ({e2}), pydub ({e3})")
    
    def _save_model_config(self):
        """Save model configuration information"""
        config_file = os.path.join(self.model_dir, 'models_config.json')
        with open(config_file, 'w') as f:
            json.dump(self.model_configs, f, indent=2)
    
    def train_model(self, training_dir: str, model_name: str, user_id: str) -> Tuple[bool, str]:
        """
        Train a voice cloning model with user's voice samples
        
        Args:
            training_dir: Directory containing training audio files
            model_name: Name for the trained model
            user_id: User identifier
        
        Returns:
            Tuple of (success: bool, message: str)
        """
        try:
            # Get list of audio files (case-insensitive)
            audio_files = []
            for ext in ['*.wav', '*.WAV', '*.mp3', '*.MP3', '*.flac', '*.FLAC', 
                       '*.ogg', '*.OGG', '*.m4a', '*.M4A', '*.aac', '*.AAC']:
                audio_files.extend(Path(training_dir).glob(ext))
            
            print(f"Found {len(audio_files)} audio files in {training_dir}")
            if len(audio_files) > 0:
                print(f"Files: {[f.name for f in audio_files]}")
            
            if len(audio_files) < 1:
                return False, "Please provide at least 1 audio sample for training"
            
            if len(audio_files) > 10:
                return False, "Maximum 10 audio samples allowed for training"
            
            print(f"Starting training with {len(audio_files)} audio files...")
            
            # Preprocess audio files
            processed_data = []
            for i, audio_file in enumerate(audio_files, 1):
                try:
                    print(f"Processing file {i}/{len(audio_files)}: {audio_file.name}")
                    # Load and preprocess audio
                    audio, sr = self._load_audio_file(str(audio_file), sr=16000)
                    
                    print(f"  - Loaded: {len(audio)/sr:.2f}s, sample rate: {sr}Hz")
                    
                    # Extract features (simplified version)
                    # In production, you would extract proper features for RVC
                    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
                    processed_data.append({
                        'filename': audio_file.name,
                        'features': mfcc,
                        'duration': len(audio) / sr
                    })
                    print(f"  - Successfully processed: {audio_file.name}")
                    
                except Exception as e:
                    print(f"  - ERROR processing {audio_file.name}: {type(e).__name__}: {e}")
                    import traceback
                    traceback.print_exc()
                    continue
            
            print(f"Successfully processed {len(processed_data)}/{len(audio_files)} files")
            
            if len(processed_data) < 1:
                # Check if m4a files were attempted
                has_m4a = any(f.suffix.lower() in ['.m4a', '.aac'] for f in audio_files)
                if has_m4a:
                    return False, (
                        "Failed to process M4A/AAC files. FFmpeg is required to process these formats. "
                        "Please install FFmpeg:\n"
                        "1. Download from: https://www.gyan.dev/ffmpeg/builds/ (Windows)\n"
                        "2. Extract and add to system PATH\n"
                        "3. Or convert your files to WAV/MP3 format first"
                    )
                return False, f"Failed to process audio samples. Processed {len(processed_data)}/{len(audio_files)} files successfully."
            
            # Simulate training process
            # In production, this would call actual RVC training pipeline
            print("Training model... (this is a simplified simulation)")
            time.sleep(2)  # Simulate training time
            
            # Save model information
            model_path = os.path.join(self.model_dir, user_id, f"{model_name}.pth")
            os.makedirs(os.path.dirname(model_path), exist_ok=True)
            
            # Create a simple model checkpoint (placeholder)
            model_data = {
                'model_name': model_name,
                'user_id': user_id,
                'training_samples': len(processed_data),
                'created_at': time.time(),
                'sample_rate': 16000
            }
            
            torch.save(model_data, model_path)
            
            # Update model config
            model_key = f"{user_id}_{model_name}"
            self.model_configs[model_key] = {
                'model_name': model_name,
                'user_id': user_id,
                'model_path': model_path,
                'training_samples': len(processed_data),
                'created_at': time.time()
            }
            self._save_model_config()
            
            total_duration = sum(d['duration'] for d in processed_data)
            return True, f"Model trained successfully! Used {len(processed_data)} samples ({total_duration:.1f}s total audio)"
        
        except Exception as e:
            return False, f"Training failed: {str(e)}"
    
    def convert_voice(self, source_audio: str, output_path: str, 
                     model_name: str, user_id: str) -> Tuple[bool, str]:
        """
        Convert source audio using trained voice model
        
        Args:
            source_audio: Path to source audio file
            output_path: Path to save converted audio
            model_name: Name of the trained model to use
            user_id: User identifier
        
        Returns:
            Tuple of (success: bool, message: str)
        """
        try:
            # Check if model exists
            model_key = f"{user_id}_{model_name}"
            if model_key not in self.model_configs:
                return False, f"Model '{model_name}' not found"
            
            model_info = self.model_configs[model_key]
            model_path = model_info['model_path']
            
            if not os.path.exists(model_path):
                return False, "Model file not found"
            
            print(f"Converting audio using model: {model_name}")
            
            # Load source audio
            audio, sr = self._load_audio_file(source_audio, sr=16000)
            
            # In production, this would use actual RVC inference pipeline
            # For now, we'll do a simple audio processing as placeholder
            
            # Apply some processing to demonstrate conversion
            # (In real implementation, this would be RVC model inference)
            processed_audio = self._apply_voice_conversion(audio, model_path)
            
            # Save converted audio
            sf.write(output_path, processed_audio, sr)
            
            duration = len(audio) / sr
            return True, f"Voice conversion completed! Duration: {duration:.1f}s"
        
        except Exception as e:
            return False, f"Conversion failed: {str(e)}"
    
    def _apply_voice_conversion(self, audio: np.ndarray, model_path: str) -> np.ndarray:
        """
        Apply voice conversion (simplified placeholder)
        In production, this would use actual RVC/So-VITS-SVC inference
        """
        # Load model checkpoint
        model_data = torch.load(model_path, map_location=self.device)
        
        # Placeholder: Apply simple audio processing
        # Real implementation would use the actual trained model
        
        # Apply pitch shift as a simple demonstration
        pitch_shift = np.random.uniform(-2, 2)
        converted_audio = librosa.effects.pitch_shift(audio, sr=16000, n_steps=pitch_shift)
        
        # Apply light filtering
        converted_audio = librosa.effects.preemphasis(converted_audio)
        
        return converted_audio
    
    def list_user_models(self, user_id: str) -> List[dict]:
        """List all trained models for a specific user"""
        user_models = []
        for key, config in self.model_configs.items():
            if config['user_id'] == user_id:
                user_models.append({
                    'model_name': config['model_name'],
                    'training_samples': config['training_samples'],
                    'created_at': config['created_at']
                })
        return user_models
    
    def delete_model(self, model_name: str, user_id: str) -> Tuple[bool, str]:
        """Delete a trained model"""
        try:
            model_key = f"{user_id}_{model_name}"
            if model_key not in self.model_configs:
                return False, "Model not found"
            
            model_info = self.model_configs[model_key]
            model_path = model_info['model_path']
            
            # Delete model file
            if os.path.exists(model_path):
                os.remove(model_path)
            
            # Remove from config
            del self.model_configs[model_key]
            self._save_model_config()
            
            return True, "Model deleted successfully"
        
        except Exception as e:
            return False, f"Failed to delete model: {str(e)}"
