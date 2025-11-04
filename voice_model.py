"""
Enhanced Voice Cloning with actual pitch conversion and spectral processing
Uses simplified RVC-inspired pipeline with real voice characteristics transfer

Quality Enhancements:
- Vocal separation for cleaner training
- Advanced F0 extraction (CREPE + Praat hybrid)
- Phase vocoder for natural spectrum blending
"""
import os
import torch
import torchaudio
import librosa
import soundfile as sf
import numpy as np
from pathlib import Path
from typing import Tuple, List, Optional
import json
import time
import pyworld as pw
import parselmouth
from scipy import signal
import torchcrepe
from audio_processor import AudioProcessor
from voice_converter_enhanced import EnhancedVoiceConverter

# Configure ffmpeg path
import platform
FFMPEG_PATH = None
if platform.system() == 'Windows':
    possible_paths = [
        r"C:\Users\oksk1\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-8.0-full_build\bin\ffmpeg.exe",
        r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
        r"C:\ffmpeg\bin\ffmpeg.exe"
    ]
    
    for ffmpeg_path in possible_paths:
        if os.path.exists(ffmpeg_path):
            FFMPEG_PATH = ffmpeg_path
            os.environ["PATH"] = os.path.dirname(ffmpeg_path) + os.pathsep + os.environ.get("PATH", "")
            print(f"FFmpeg found at: {ffmpeg_path}")
            break


class VoiceCloner:
    """
    Improved voice cloning with real pitch and formant conversion
    Quality enhancements: vocal separation, hybrid F0, phase vocoder
    """
    
    def __init__(self, model_dir: str, target_sr: int = 48000):
        self.model_dir = model_dir
        self.target_sr = target_sr
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.models = {}
        self.model_configs = {}
        self.audio_processor = AudioProcessor(target_sr=target_sr, min_duration_minutes=10)
        self.enhanced_converter = EnhancedVoiceConverter(target_sr=target_sr)
        
        # Try to load Demucs for vocal separation (optional)
        self.demucs_model = None
        try:
            from demucs.pretrained import get_model
            from demucs.apply import apply_model
            self.demucs_model = get_model('htdemucs')
            self.demucs_apply = apply_model
            print("✓ Demucs vocal separation enabled")
        except Exception as e:
            print(f"⚠ Demucs not available (optional): {e}")
        
        print(f"Device: {self.device}")
        print(f"Target sample rate: {self.target_sr} Hz")
        
        # Load existing models
        self._load_existing_models()
    
    def _load_existing_models(self):
        """Load information about existing trained models"""
        config_file = os.path.join(self.model_dir, 'models_config.json')
        if os.path.exists(config_file):
            with open(config_file, 'r') as f:
                self.model_configs = json.load(f)
    
    def _save_model_config(self):
        """Save model configuration information"""
        config_file = os.path.join(self.model_dir, 'models_config.json')
        with open(config_file, 'w') as f:
            json.dump(self.model_configs, f, indent=2)
    
    def _extract_pitch_stats(self, audio: np.ndarray, sr: int) -> dict:
        """
        Extract pitch statistics using hybrid CREPE + Praat approach
        CREPE for accuracy, Praat for robustness
        
        Returns:
            Dict with mean_f0, std_f0, median_f0, etc.
        """
        try:
            # Method 1: Try CREPE first (most accurate for clean audio)
            try:
                audio_torch = torch.from_numpy(audio).float().unsqueeze(0)
                
                # Use CREPE for F0 estimation
                f0_crepe, confidence = torchcrepe.predict(
                    audio_torch,
                    sr,
                    hop_length=160,
                    fmin=50,
                    fmax=550,
                    model='full',
                    batch_size=512,
                    device=str(self.device)
                )
                
                f0_crepe = f0_crepe.squeeze().cpu().numpy()
                confidence = confidence.squeeze().cpu().numpy()
                
                # Filter by confidence
                f0_values = f0_crepe[confidence > 0.5]
                
                if len(f0_values) > 10:
                    return {
                        'mean_f0': float(np.mean(f0_values)),
                        'std_f0': float(np.std(f0_values)),
                        'median_f0': float(np.median(f0_values)),
                        'min_f0': float(np.min(f0_values)),
                        'max_f0': float(np.max(f0_values))
                    }
            except Exception as crepe_error:
                print(f"CREPE failed, falling back to Praat: {crepe_error}")
            
            # Method 2: Fallback to Praat for robustness
            snd = parselmouth.Sound(audio, sampling_frequency=sr)
            pitch = snd.to_pitch(time_step=0.01, pitch_floor=75.0, pitch_ceiling=600.0)
            
            pitch_values = pitch.selected_array['frequency']
            pitch_values = pitch_values[pitch_values > 0]  # Remove unvoiced frames
            
            if len(pitch_values) == 0:
                return {'mean_f0': 0, 'std_f0': 0, 'median_f0': 0, 'min_f0': 0, 'max_f0': 0}
            
            return {
                'mean_f0': float(np.mean(pitch_values)),
                'std_f0': float(np.std(pitch_values)),
                'median_f0': float(np.median(pitch_values)),
                'min_f0': float(np.min(pitch_values)),
                'max_f0': float(np.max(pitch_values))
            }
        except Exception as e:
            print(f"All pitch extraction methods failed: {e}")
            return {'mean_f0': 0, 'std_f0': 0, 'median_f0': 0, 'min_f0': 0, 'max_f0': 0}
    
    def _separate_vocals(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """
        Separate vocals from music using Demucs (if available)
        
        Args:
            audio: Input audio (mono)
            sr: Sample rate
        
        Returns:
            Vocal-only audio (mono)
        """
        if self.demucs_model is None:
            return audio  # Return original if separation not available
        
        try:
            # Demucs requires stereo input - duplicate mono to stereo
            audio_stereo = np.stack([audio, audio])  # Shape: (2, samples)
            audio_torch = torch.from_numpy(audio_stereo).float().unsqueeze(0)  # Shape: (1, 2, samples)
            
            # Resample to 44.1kHz for Demucs
            if sr != 44100:
                resampler = torchaudio.transforms.Resample(sr, 44100)
                audio_torch = resampler(audio_torch)
            
            # Apply Demucs
            with torch.no_grad():
                sources = self.demucs_apply(self.demucs_model, audio_torch.to(self.device), device=self.device)
            
            # Extract vocals (index 3 in htdemucs: drums=0, bass=1, other=2, vocals=3)
            vocals_stereo = sources[0, 3].cpu().numpy()  # Shape: (2, samples)
            
            # Convert back to mono (average channels)
            vocals_mono = np.mean(vocals_stereo, axis=0)
            
            # Resample back if needed
            if sr != 44100:
                vocals_mono = librosa.resample(vocals_mono, orig_sr=44100, target_sr=sr)
            
            print("  ✓ Vocals separated from music")
            return vocals_mono
        
        except Exception as e:
            print(f"  ⚠ Vocal separation failed, using original: {e}")
            return audio
    
    def _extract_spectral_envelope(self, audio: np.ndarray, sr: int) -> tuple:
        """
        Extract spectral envelope using WORLD vocoder
        
        Returns:
            Tuple of (spectral_envelope, f0, aperiodicity)
        """
        try:
            audio_double = audio.astype(np.float64)
            
            # Extract F0, spectral envelope, and aperiodicity using WORLD
            f0, timeaxis = pw.harvest(audio_double, sr)
            sp = pw.cheaptrick(audio_double, f0, timeaxis, sr)
            ap = pw.d4c(audio_double, f0, timeaxis, sr)
            
            return sp, f0, ap
        except Exception as e:
            print(f"WORLD vocoder extraction failed: {e}")
            return None, None, None
    
    def train_model(self, training_dir: str, model_name: str, user_id: str) -> Tuple[bool, str]:
        """
        Train voice model by extracting voice characteristics
        
        Args:
            training_dir: Directory containing training audio files
            model_name: Name for the trained model
            user_id: User identifier
        
        Returns:
            Tuple of (success: bool, message: str)
        """
        try:
            print(f"\n{'='*60}")
            print(f"STARTING MODEL TRAINING: {model_name}")
            print(f"{'='*60}\n")
            
            # Step 1: Preprocess all audio files
            print("Step 1: Preprocessing audio files...")
            processed_dir = os.path.join(training_dir, 'processed')
            processed_files = self.audio_processor.batch_process(
                training_dir,
                processed_dir,
                FFMPEG_PATH
            )
            
            if len(processed_files) < 1:
                return False, "No audio files were successfully processed"
            
            print(f"\n✓ Preprocessed {len(processed_files)} files")
            
            # Step 2: Extract voice characteristics
            print("\nStep 2: Extracting voice characteristics...")
            pitch_stats_list = []
            spectral_envelopes = []
            total_duration = 0
            
            for i, audio_file in enumerate(processed_files, 1):
                print(f"  [{i}/{len(processed_files)}] Analyzing {Path(audio_file).name}...")
                
                # Load as stereo first for vocal separation
                audio_raw, sr = librosa.load(audio_file, sr=self.target_sr, mono=False)
                
                # Separate vocals if model is available (needs stereo input)
                if self.demucs_model is not None:
                    # Ensure stereo format
                    if audio_raw.ndim == 1:
                        audio_stereo = np.stack([audio_raw, audio_raw])
                    else:
                        audio_stereo = audio_raw
                    
                    # Average to mono for processing
                    audio_mono = np.mean(audio_stereo, axis=0)
                    audio = self._separate_vocals(audio_mono, int(sr))
                else:
                    # Convert to mono if not using separation
                    if audio_raw.ndim == 1:
                        audio = audio_raw
                    else:
                        audio = np.mean(audio_raw, axis=0)
                
                duration = len(audio) / sr
                total_duration += duration
                
                # Extract pitch stats
                pitch_stats = self._extract_pitch_stats(audio, int(sr))
                pitch_stats_list.append(pitch_stats)
                
                print(f"    - Duration: {duration:.1f}s, Mean F0: {pitch_stats['mean_f0']:.1f} Hz")
            
            # Compute average voice characteristics
            avg_pitch_stats = {
                'mean_f0': np.mean([p['mean_f0'] for p in pitch_stats_list if p['mean_f0'] > 0]),
                'std_f0': np.mean([p['std_f0'] for p in pitch_stats_list if p['std_f0'] > 0]),
                'median_f0': np.median([p['median_f0'] for p in pitch_stats_list if p['median_f0'] > 0])
            }
            
            print(f"\n✓ Average voice characteristics extracted:")
            print(f"  - Mean F0: {avg_pitch_stats['mean_f0']:.1f} Hz")
            print(f"  - Std F0: {avg_pitch_stats['std_f0']:.1f} Hz")
            print(f"  - Total training duration: {total_duration/60:.1f} minutes")
            
            # Step 3: Save model
            print("\nStep 3: Saving model...")
            model_path = os.path.join(self.model_dir, user_id, f"{model_name}.pth")
            os.makedirs(os.path.dirname(model_path), exist_ok=True)
            
            model_data = {
                'model_name': model_name,
                'user_id': user_id,
                'training_samples': len(processed_files),
                'created_at': time.time(),
                'sample_rate': self.target_sr,
                'total_duration_minutes': total_duration / 60,
                'pitch_stats': avg_pitch_stats,
                'processed_files': [str(Path(f).name) for f in processed_files]
            }
            
            torch.save(model_data, model_path)
            
            # Update model config
            model_key = f"{user_id}_{model_name}"
            self.model_configs[model_key] = {
                'model_name': model_name,
                'user_id': user_id,
                'model_path': model_path,
                'training_samples': len(processed_files),
                'created_at': time.time(),
                'pitch_stats': avg_pitch_stats
            }
            self._save_model_config()
            
            print(f"\n{'='*60}")
            print(f"✓ MODEL TRAINING COMPLETED SUCCESSFULLY")
            print(f"{'='*60}\n")
            
            return True, f"Model trained successfully! Used {len(processed_files)} samples ({total_duration/60:.1f} minutes total)"
        
        except Exception as e:
            import traceback
            traceback.print_exc()
            return False, f"Training failed: {str(e)}"
    
    def convert_voice(
        self, 
        source_audio: str, 
        output_path: str, 
        model_name: str, 
        user_id: str,
        pitch_shift: Optional[float] = None,
        formant_shift: float = 0.0,
        index_rate: float = 0.5
    ) -> Tuple[bool, str]:
        """
        Convert source audio using trained voice model with improved pitch/formant conversion
        
        Args:
            source_audio: Path to source audio file
            output_path: Path to save converted audio
            model_name: Name of the trained model to use
            user_id: User identifier
            pitch_shift: Manual pitch shift in semitones (None = auto from model)
            formant_shift: Formant shift (-1.0 to 1.0, for gender conversion)
            index_rate: How much to apply voice characteristics (0.0 to 1.0)
        
        Returns:
            Tuple of (success: bool, message: str)
        """
        try:
            print(f"\n{'='*60}")
            print(f"STARTING VOICE CONVERSION")
            print(f"{'='*60}\n")
            
            # Check if model exists
            model_key = f"{user_id}_{model_name}"
            if model_key not in self.model_configs:
                return False, f"Model '{model_name}' not found"
            
            model_info = self.model_configs[model_key]
            model_path = model_info['model_path']
            
            if not os.path.exists(model_path):
                return False, "Model file not found"
            
            print(f"Using model: {model_name}")
            
            # Load model data (weights_only=False for numpy objects)
            model_data = torch.load(model_path, map_location=self.device, weights_only=False)
            target_pitch_stats = model_data['pitch_stats']
            
            print(f"Target voice - Mean F0: {target_pitch_stats['mean_f0']:.1f} Hz")
            
            # Load source audio (load as stereo first for vocal separation)
            print("\nLoading source audio...")
            audio_raw, sr = librosa.load(source_audio, sr=self.target_sr, mono=False)
            
            # Separate vocals if available (needs stereo input)
            if self.demucs_model is not None:
                print("\nSeparating vocals...")
                # Convert to mono for processing
                if audio_raw.ndim == 1:
                    audio = audio_raw
                else:
                    audio = np.mean(audio_raw, axis=0)
                audio = self._separate_vocals(audio, int(sr))
            else:
                # Convert to mono if not using separation
                if audio_raw.ndim == 1:
                    audio = audio_raw
                else:
                    audio = np.mean(audio_raw, axis=0)
            
            duration = len(audio) / sr
            print(f"Source duration: {duration:.1f}s")
            
            # Extract source pitch
            print("\nExtracting source pitch...")
            source_pitch_stats = self._extract_pitch_stats(audio, int(sr))
            print(f"Source voice - Mean F0: {source_pitch_stats['mean_f0']:.1f} Hz")
            
            # Calculate pitch shift if not provided
            if pitch_shift is None and source_pitch_stats['mean_f0'] > 0 and target_pitch_stats['mean_f0'] > 0:
                # Calculate semitones needed to match target pitch
                pitch_shift_value = 12 * np.log2(target_pitch_stats['mean_f0'] / source_pitch_stats['mean_f0'])
                print(f"Auto pitch shift: {pitch_shift_value:+.2f} semitones")
            else:
                pitch_shift_value = pitch_shift if pitch_shift is not None else 0.0
                print(f"Manual pitch shift: {pitch_shift_value:+.2f} semitones")
            
            # Apply enhanced voice conversion using WORLD vocoder
            print("\nApplying enhanced voice conversion (WORLD vocoder)...")
            
            try:
                converted_audio = self.enhanced_converter.convert_voice(
                    source_audio=audio,
                    source_sr=int(sr),
                    source_f0_mean=source_pitch_stats['mean_f0'],
                    target_f0_mean=target_pitch_stats['mean_f0'],
                    conversion_strength=index_rate,
                    formant_shift=formant_shift,
                    preserve_energy=True
                )
                
                print("  ✓ Voice conversion completed with WORLD vocoder")
            except Exception as e:
                print(f"  ⚠ WORLD vocoder failed: {e}")
                print("  Falling back to simple pitch shifting...")
                
                # Fallback to simple pitch shifting
                converted_audio = librosa.effects.pitch_shift(
                    audio, 
                    sr=int(sr), 
                    n_steps=pitch_shift_value,
                    n_fft=2048,
                    hop_length=512
                )
                
                # Apply index rate (blend original and converted)
                if index_rate < 1.0:
                    converted_audio = (1 - index_rate) * audio + index_rate * converted_audio
            
            # Apply quality enhancement
            print("  Applying quality enhancement...")
            converted_audio = self.enhanced_converter.enhance_quality(
                converted_audio,
                int(sr),
                apply_denoising=True,
                apply_enhancement=True
            )
            
            # Normalize
            converted_audio = librosa.util.normalize(converted_audio)
            
            # Save
            print(f"\nSaving converted audio to: {output_path}")
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            sf.write(output_path, converted_audio, sr)
            
            print(f"\n{'='*60}")
            print(f"✓ VOICE CONVERSION COMPLETED SUCCESSFULLY")
            print(f"{'='*60}\n")
            
            return True, f"Voice conversion completed! Duration: {duration:.1f}s, Pitch shift: {pitch_shift_value:+.2f} semitones"
        
        except Exception as e:
            import traceback
            traceback.print_exc()
            return False, f"Conversion failed: {str(e)}"
    
    def list_user_models(self, user_id: str) -> List[dict]:
        """List all trained models for a specific user"""
        user_models = []
        for key, config in self.model_configs.items():
            if config['user_id'] == user_id:
                user_models.append({
                    'model_name': config['model_name'],
                    'training_samples': config['training_samples'],
                    'created_at': config['created_at'],
                    'pitch_stats': config.get('pitch_stats', {})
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
