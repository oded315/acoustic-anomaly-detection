import librosa
import numpy as np
import pandas as pd
import os
import glob
from sklearn.model_selection import train_test_split

# ==========================================
# Part 1: Feature Extraction Functions
# ==========================================

def get_zcr_features(y):
    # Calculate zero crossing rate statistics.
    zcr = librosa.feature.zero_crossing_rate(y)
    
    # Extract statistics
    return {
        "zcr_mean": np.mean(zcr),
        "zcr_var": np.var(zcr)
    }

def get_fft_features(y):
    # Calculate STFT. np.abs converts complex numbers to magnitudes
    stft_matrix = np.abs(librosa.stft(y))
    
    # stft_matrix has shape (Frequency Bins, Time Frames). 
    # We want to average across time (axis=1) to get a single frequency profile
    frequency_profile = np.mean(stft_matrix, axis=1)
    
    # To reduce dimensionality, we can just return the mean and variance 
    # of the frequency bands, or return the whole profile (1025 numbers)
    return {
        "stft_mean": np.mean(frequency_profile),
        "stft_var": np.var(frequency_profile),
        # Optional: return the dominant (loudest) frequency
        "dominant_freq": np.max(frequency_profile)
    }

def get_mfcc_features(y, sr, n_mfcc=13):
    """
    Extracts Mel-Frequency Cepstral Coefficients (MFCCs).
    Optimized to accept pre-loaded audio (y, sr) to prevent redundant I/O.
    """
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    mfccs_mean = np.mean(mfccs, axis=1)
    
    # Store each MFCC as a separate column for tabular ML processing
    return {f"mfcc_{i+1}": mfccs_mean[i] for i in range(n_mfcc)}

def get_log_mel_spectrogram(y, sr, n_fft=2048, hop_length=512, n_mels=128):
    """
    Generates a Log-Mel Spectrogram.
    Optimized to accept pre-loaded audio (y, sr).
    """
    mel_spec = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels
    )
    log_mel_spec = librosa.power_to_db(mel_spec, ref=np.max)
    
    # Returns the 2D array. Note: For classical ML models, you'll likely use the 
    # 1D features (ZCR, FFT, MFCC), while this 2D matrix is kept for CNNs.
    return {
        "log_mel_spectrogram": log_mel_spec
    }

# ==========================================
# Part 2: Unified Processing & File Operations
# ==========================================

def process_audio_file(file_path):
    """
    Loads an audio file and extracts Time and Frequency features.
    """
    # 1. Load the data (from Week 1)
    y, sr = librosa.load(file_path, sr=None)
    
    # 2. Extract Features
    features = {}
    # hi daniel
    features.update(get_zcr_features(y))
    features.update(get_fft_features(y))
    features.update(get_mfcc_features(y, sr))
    features.update(get_log_mel_spectrogram(y, sr))
    
    # --- New Acoustic Features ---
    # RMS Energy
    rms = librosa.feature.rms(y=y)
    features['rms_mean'] = np.mean(rms)
    features['rms_var'] = np.var(rms)

    # Spectral Centroid
    cent = librosa.feature.spectral_centroid(y=y, sr=sr)
    features['centroid_mean'] = np.mean(cent)
    features['centroid_var'] = np.var(cent)

    # Spectral Flatness
    flatness = librosa.feature.spectral_flatness(y=y)
    features['flatness_mean'] = np.mean(flatness)
    features['flatness_var'] = np.var(flatness)
    
    # 3. Add metadata labels (Is it normal or abnormal?)
    features['label'] = "abnormal" if "abnormal" in file_path else "normal"
    features['filename'] = file_path

    # 4. Attempt to parse standard MIMII metadata from the relative path
    # Assumes a structure like: ./dataset/[machine_type]/[machine_id]/[condition]/file.wav
    parts = file_path.split(os.sep)
    if len(parts) >= 4:
        try:
            features['machine_type'] = parts[-4]
            features['machine_id'] = parts[-3]
        except IndexError:
            pass
    
    return features

def create_target_manifest(base_dataset_path, machine_type, machine_id):
    """
    Creates a clean tracking manifest of normal and abnormal file paths for a single machine asset.
    """
    # Ensure standardized, OS-agnostic pathing
    normal_dir = os.path.join(base_dataset_path, machine_type, machine_id, "normal")
    abnormal_dir = os.path.join(base_dataset_path, machine_type, machine_id, "abnormal")
    
    normal_files = glob.glob(os.path.join(normal_dir, "*.wav"))
    abnormal_files = glob.glob(os.path.join(abnormal_dir, "*.wav"))
    
    print(f"Asset Log [{machine_type} - {machine_id}]: Found {len(normal_files)} normal and {len(abnormal_files)} abnormal files.")
    
    if not normal_files and not abnormal_files:
        print("Warning: No files found. Please ensure your audio data is placed in the './dataset' directory relative to this script.")
        return {"train": [], "test": []}
        
    # Stratify and Split the NORMAL files into Train and Test (80/20 split)
    train_normal, test_normal = train_test_split(normal_files, test_size=0.20, random_state=42)
    
    # Define assignments
    manifest = {
        "train": [(f, "normal") for f in train_normal],
        "test": [(f, "normal") for f in test_normal] + [(f, "abnormal") for f in abnormal_files]
    }
    
    return manifest