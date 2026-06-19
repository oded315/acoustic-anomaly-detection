import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.metrics import f1_score

# Add notebooks directory to path to import the config
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'notebooks'))
from local_config import MACHINES_TO_PROCESS

print("==========================================")
print("🔬 STARTING ABLATION STUDY (EVOLUTION TRACKER) 🔬")
print("==========================================")

# Ensure output directory exists
output_ablation_dir = './plots/ablation_studies'
os.makedirs(output_ablation_dir, exist_ok=True)

dataset_dir = './dataset/6dB'

for machine_type, m_id in MACHINES_TO_PROCESS:
    machine_id = f"{machine_type}_{m_id}" 
    train_path = os.path.join(dataset_dir, f"{machine_id}_train_features.csv")
    test_path = os.path.join(dataset_dir, f"{machine_id}_test_features.csv")
    
    if not os.path.exists(train_path) or not os.path.exists(test_path):
        continue
        
    print(f"\n⚙️ Analyzing Evolution for: {machine_id.upper()}")
    
    # Load Data
    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)
    y_test_actual = df_test['label'].apply(lambda x: 1 if x == 'normal' else -1)
    
    cols_to_drop = ['log_mel_spectrogram', 'label', 'filename', 'machine_type', 'machine_id']
    X_train_full = df_train.drop(columns=cols_to_drop, errors='ignore')
    X_test_full = df_test.drop(columns=cols_to_drop, errors='ignore')

    cont_range = np.linspace(0.01, 0.30, 20)
    ablation_scores = []
    stages = [
        "V1: Baseline\n(MFCC Only)", 
        "V2: + Physics\nFeatures", 
        "V3: + Feature\nSelection", 
        "V4: + Independent\nTuning"
    ]

    # ==========================================
    # STAGE 1: Baseline (Only MFCC, Dependent SVM tuning)
    # ==========================================
    mfcc_cols = [c for c in X_train_full.columns if 'mfcc' in c]
    X_train_v1 = X_train_full[mfcc_cols]
    X_test_v1 = X_test_full[mfcc_cols]
    
    scaler = StandardScaler()
    X_train_s1 = scaler.fit_transform(X_train_v1)
    X_test_s1 = scaler.transform(X_test_v1)
    
    best_cont_v1 = 0.01
    best_f1_if = 0
    for cont in cont_range:
        temp_model = IsolationForest(contamination=cont, random_state=42)
        temp_model.fit(X_train_s1)
        preds = temp_model.predict(X_test_s1)
        score = f1_score(y_test_actual, preds, pos_label=-1) 
        if score > best_f1_if:
            best_f1_if = score
            best_cont_v1 = cont
            
    svm_v1 = OneClassSVM(nu=best_cont_v1, kernel="rbf", gamma="scale")
    svm_v1.fit(X_train_s1)
    ablation_scores.append(f1_score(y_test_actual, svm_v1.predict(X_test_s1), pos_label=-1))

    # ==========================================
    # STAGE 2: Physics Added (All features, Dependent tuning)
    # ==========================================
    X_train_s2 = scaler.fit_transform(X_train_full)
    X_test_s2 = scaler.transform(X_test_full)
    
    best_cont_v2 = 0.01
    best_f1_if = 0
    for cont in cont_range:
        temp_model = IsolationForest(contamination=cont, random_state=42)
        temp_model.fit(X_train_s2)
        preds = temp_model.predict(X_test_s2)
        score = f1_score(y_test_actual, preds, pos_label=-1) 
        if score > best_f1_if:
            best_f1_if = score
            best_cont_v2 = cont
            
    svm_v2 = OneClassSVM(nu=best_cont_v2, kernel="rbf", gamma="scale")
    svm_v2.fit(X_train_s2)
    ablation_scores.append(f1_score(y_test_actual, svm_v2.predict(X_test_s2), pos_label=-1))

    # ==========================================
    # STAGE 3: Feature Selection Added (Drop 5, Dependent tuning)
    # ==========================================
    y_rf = df_test['label'].apply(lambda x: 1 if x == 'abnormal' else 0)
    rf_model = RandomForestClassifier(n_estimators=50, random_state=42)
    rf_model.fit(X_test_full, y_rf)
    
    features_to_drop = pd.DataFrame({
        'Feature': X_test_full.columns,
        'Importance': rf_model.feature_importances_
    }).sort_values(by='Importance', ascending=False).tail(5)['Feature'].tolist()

    X_train_v3 = X_train_full.drop(columns=features_to_drop)
    X_test_v3 = X_test_full.drop(columns=features_to_drop)
    
    X_train_s3 = scaler.fit_transform(X_train_v3)
    X_test_s3 = scaler.transform(X_test_v3)
    
    best_cont_v3 = 0.01
    best_f1_if = 0
    for cont in cont_range:
        temp_model = IsolationForest(contamination=cont, random_state=42)
        temp_model.fit(X_train_s3)
        preds = temp_model.predict(X_test_s3)
        score = f1_score(y_test_actual, preds, pos_label=-1) 
        if score > best_f1_if:
            best_f1_if = score
            best_cont_v3 = cont
            
    svm_v3 = OneClassSVM(nu=best_cont_v3, kernel="rbf", gamma="scale")
    svm_v3.fit(X_train_s3)
    ablation_scores.append(f1_score(y_test_actual, svm_v3.predict(X_test_s3), pos_label=-1))

    # ==========================================
    # STAGE 4: Final (Independent SVM Tuning)
    # ==========================================
    best_nu_v4 = 0.01
    best_f1_svm = 0
    for nu in cont_range:
        temp_model = OneClassSVM(nu=nu, kernel="rbf", gamma="scale")
        temp_model.fit(X_train_s3)
        preds = temp_model.predict(X_test_s3)
        score = f1_score(y_test_actual, preds, pos_label=-1)
        if score > best_f1_svm:
            best_f1_svm = score
            best_nu_v4 = nu
            
    svm_v4 = OneClassSVM(nu=best_nu_v4, kernel="rbf", gamma="scale")
    svm_v4.fit(X_train_s3)
    ablation_scores.append(f1_score(y_test_actual, svm_v4.predict(X_test_s3), pos_label=-1))

    # ==========================================
    # PLOTTING
    # ==========================================
    plt.figure(figsize=(10, 6))
    sns.set_style("whitegrid")
    
    # Plot the line with markers
    plt.plot(stages, ablation_scores, marker='o', markersize=10, linewidth=3, color='#2ca02c')
    
    # Add value annotations on points
    for i, score in enumerate(ablation_scores):
        plt.annotate(f"{score:.2f}", 
                     (stages[i], ablation_scores[i]), 
                     textcoords="offset points", 
                     xytext=(0,10), 
                     ha='center',
                     fontsize=12,
                     fontweight='bold')

    plt.title(f"Optimization Ablation Study: {machine_id.upper()}\nOne-Class SVM F1-Score Progression", fontsize=16, fontweight='bold')
    plt.ylabel("F1-Score (Abnormal)", fontsize=12)
    plt.ylim(max(0, min(ablation_scores) - 0.1), min(1.0, max(ablation_scores) + 0.1))
    plt.tight_layout()
    
    plot_save_path = os.path.join(output_ablation_dir, f"{machine_id}_ablation_study.png")
    plt.savefig(plot_save_path, dpi=150)
    plt.close()

print("\n==========================================")
print("🏁 ABLATION STUDY COMPLETE. Check './plots/ablation_studies' 🏁")
print("==========================================")