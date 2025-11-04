"""
Enhanced Voice Conversion with better quality
Uses WORLD vocoder + Rubberband for time/pitch manipulation
"""
import os
import numpy as np
import librosa
import soundfile as sf
import pyworld as pw
import parselmouth
from scipy import signal as scipy_signal
from typing import Tuple, Optional
import pyrubberband as pyrb


class EnhancedVoiceConverter:
    """
    Enhanced voice conversion using WORLD vocoder and advanced signal processing
    Much better quality than simple pitch shifting
    """
    
    def __init__(self, target_sr: int = 48000):
        self.target_sr = target_sr
    
    def extract_features(self, audio: np.ndarray, sr: int) -> dict:
        """
        Extract voice features using WORLD vocoder
        
        Args:
            audio: Audio signal (mono)
            sr: Sample rate
            
        Returns:
            Dictionary with f0, sp (spectral envelope), ap (aperiodicity)
        """
        audio_double = audio.astype(np.float64)
        
        # Extract fundamental frequency (F0)
        f0, timeaxis = pw.harvest(audio_double, sr)
        
        # Extract spectral envelope
        sp = pw.cheaptrick(audio_double, f0, timeaxis, sr)
        
        # Extract aperiodicity
        ap = pw.d4c(audio_double, f0, timeaxis, sr)
        
        return {
            'f0': f0,
            'sp': sp,
            'ap': ap,
            'timeaxis': timeaxis
        }
    
    def modify_f0(self, f0: np.ndarray, source_mean: float, target_mean: float, strength: float = 1.0) -> np.ndarray:
        """
        Modify F0 to match target voice characteristics
        
        Args:
            f0: Original F0 contour
            source_mean: Source mean F0
            target_mean: Target mean F0
            strength: Conversion strength (0.0 to 1.0)
            
        Returns:
            Modified F0 contour
        """
        # Calculate pitch shift ratio
        if source_mean > 0 and target_mean > 0:
            ratio = target_mean / source_mean
        else:
            ratio = 1.0
        
        # Apply conversion with strength control
        modified_f0 = f0.copy()
        voiced = f0 > 0
        
        if np.any(voiced):
            # Shift pitch while preserving contour
            modified_f0[voiced] = f0[voiced] * (ratio ** strength)
        
        return modified_f0
    
    def modify_spectral_envelope(
        self, 
        sp: np.ndarray, 
        f0_ratio: float, 
        formant_shift: float = 0.0
    ) -> np.ndarray:
        """
        Modify spectral envelope for voice conversion
        
        Args:
            sp: Spectral envelope
            f0_ratio: F0 modification ratio
            formant_shift: Formant shift amount (-1.0 to 1.0)
            
        Returns:
            Modified spectral envelope
        """
        modified_sp = sp.copy()
        
        # Apply formant shifting if requested
        if abs(formant_shift) > 0.01:
            formant_ratio = 2 ** formant_shift
            
            # Frequency warping for formant shift
            n_freqs = sp.shape[1]
            freq_axis = np.arange(n_freqs)
            
            for i in range(sp.shape[0]):
                # Warp frequency axis
                warped_axis = freq_axis * formant_ratio
                warped_axis = np.clip(warped_axis, 0, n_freqs - 1)
                
                # Interpolate spectral envelope
                modified_sp[i] = np.interp(freq_axis, warped_axis, sp[i])
        
        return modified_sp
    
    def synthesize(
        self, 
        f0: np.ndarray, 
        sp: np.ndarray, 
        ap: np.ndarray, 
        sr: int
    ) -> np.ndarray:
        """
        Synthesize audio from WORLD vocoder features
        
        Args:
            f0: Fundamental frequency contour
            sp: Spectral envelope
            ap: Aperiodicity
            sr: Sample rate
            
        Returns:
            Synthesized audio
        """
        audio = pw.synthesize(f0, sp, ap, sr)
        return audio.astype(np.float32)
    
    def convert_voice(
        self,
        source_audio: np.ndarray,
        source_sr: int,
        source_f0_mean: float,
        target_f0_mean: float,
        conversion_strength: float = 0.8,
        formant_shift: float = 0.0,
        preserve_energy: bool = True
    ) -> np.ndarray:
        """
        Convert voice using WORLD vocoder
        
        Args:
            source_audio: Source audio (mono)
            source_sr: Source sample rate
            source_f0_mean: Source mean F0
            target_f0_mean: Target mean F0
            conversion_strength: How much to apply conversion (0.0-1.0)
            formant_shift: Formant shift amount (-1.0 to 1.0)
            preserve_energy: Preserve original energy envelope
            
        Returns:
            Converted audio
        """
        print("  Extracting voice features...")
        features = self.extract_features(source_audio, source_sr)
        
        print("  Modifying pitch...")
        f0_ratio = target_f0_mean / source_f0_mean if source_f0_mean > 0 else 1.0
        modified_f0 = self.modify_f0(
            features['f0'], 
            source_f0_mean, 
            target_f0_mean,
            conversion_strength
        )
        
        print("  Modifying spectral envelope...")
        modified_sp = self.modify_spectral_envelope(
            features['sp'],
            f0_ratio,
            formant_shift
        )
        
        print("  Synthesizing audio...")
        converted = self.synthesize(
            modified_f0,
            modified_sp,
            features['ap'],
            source_sr
        )
        
        # Preserve energy envelope if requested
        if preserve_energy:
            # Match RMS energy
            original_rms = np.sqrt(np.mean(source_audio ** 2))
            converted_rms = np.sqrt(np.mean(converted ** 2))
            
            if converted_rms > 0:
                converted = converted * (original_rms / converted_rms)
        
        # Normalize
        converted = librosa.util.normalize(converted)
        
        return converted
    
    def time_stretch_with_quality(
        self,
        audio: np.ndarray,
        sr: int,
        rate: float = 1.0
    ) -> np.ndarray:
        """
        High-quality time stretching using Rubberband
        
        Args:
            audio: Input audio
            sr: Sample rate
            rate: Time stretch rate (>1.0 = faster, <1.0 = slower)
            
        Returns:
            Time-stretched audio
        """
        if abs(rate - 1.0) < 0.01:
            return audio
        
        try:
            stretched = pyrb.time_stretch(audio, sr, rate)
            return stretched
        except Exception as e:
            print(f"  Rubberband time stretch failed: {e}, using librosa fallback")
            stretched = librosa.effects.time_stretch(audio, rate=rate)
            return stretched
    
    def enhance_quality(
        self,
        audio: np.ndarray,
        sr: int,
        apply_denoising: bool = True,
        apply_enhancement: bool = True
    ) -> np.ndarray:
        """
        Apply quality enhancement to audio
        
        Args:
            audio: Input audio
            sr: Sample rate
            apply_denoising: Apply spectral gating denoising
            apply_enhancement: Apply harmonic enhancement
            
        Returns:
            Enhanced audio
        """
        enhanced = audio.copy()
        
        if apply_denoising:
            # Simple spectral gating
            stft = librosa.stft(enhanced)
            magnitude, phase = np.abs(stft), np.angle(stft)
            
            # Estimate noise floor
            noise_floor = np.median(magnitude, axis=1, keepdims=True)
            
            # Apply gating
            mask = magnitude > (noise_floor * 1.5)
            stft_gated = magnitude * mask * np.exp(1j * phase)
            
            enhanced = librosa.istft(stft_gated)
        
        if apply_enhancement:
            # Harmonic/percussive separation and enhancement
            harmonic, percussive = librosa.effects.hpss(enhanced, margin=2.0)
            
            # Boost harmonics slightly
            enhanced = 0.6 * harmonic + 0.4 * percussive
        
        return enhanced
