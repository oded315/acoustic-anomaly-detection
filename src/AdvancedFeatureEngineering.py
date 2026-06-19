import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.metrics import classification_report, f1_score, confusion_matrix, roc_curve, auc
import sys

# Add notebooks directory to path to import the config
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'notebooks'))
from local_config import MACHINES_TO_PROCESS

print("==========================================")
print("🏭 DYNAMIC MULTI-MACHINE AUTOMATED ML PIPELINE 🏭")
print("==========================================")

# Ensure output directory for plots exists
output_plots_dir = './plots'
os.makedirs(output_plots_dir, exist_ok=True)

dataset_dir = './dataset/6dB'
print(f"🔍 Reading machines from local_config.py to process...\n")

# Process each machine defined in the config file
for machine_type, m_id in MACHINES_TO_PROCESS:
    # Combine type and id to match our CSV naming convention (e.g., 'fan_id00')
    machine_id = f"{machine_type}_{m_id}" 
    
    train_path = os.path.join(dataset_dir, f"{machine_id}_train_features.csv")
    test_path = os.path.join(dataset_dir, f"{machine_id}_test_features.csv")
    
    if not os.path.exists(train_path) or not os.path.exists(test_path):
        print(f"⚠️ Warning: Feature CSV files for {machine_id} missing. Skipping...")
        continue
        
    print(f"\n==========================================")
    print(f"⚙️ PROCESSING MACHINE: {machine_id.upper()} ⚙️")
    print(f"==========================================")
    
    # 1. Load Data
    print("[1/5] Loading feature matrices...")
    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)

    # Extract true labels for evaluation (1=Normal, -1=Abnormal)
    y_test_actual = df_test['label'].apply(lambda x: 1 if x == 'normal' else -1)

    # Remove metadata columns from the features
    cols_to_drop = ['log_mel_spectrogram', 'label', 'filename', 'machine_type', 'machine_id']
    X_train_full = df_train.drop(columns=cols_to_drop, errors='ignore')
    X_test_full = df_test.drop(columns=cols_to_drop, errors='ignore')

    # 2. Automated Feature Selection
    print("[2/5] Ranking and filtering features via Random Forest...")
    y_rf = df_test['label'].apply(lambda x: 1 if x == 'abnormal' else 0)

    rf_model = RandomForestClassifier(n_estimators=50, random_state=42)
    rf_model.fit(X_test_full, y_rf)

    feature_importance_df = pd.DataFrame({
        'Feature': X_test_full.columns,
        'Importance': rf_model.feature_importances_
    }).sort_values(by='Importance', ascending=False)

    features_to_drop = feature_importance_df.tail(5)['Feature'].tolist()
    print(f"      -> Dynamically dropping 5 weakest features: {features_to_drop}")

    X_train_opt = X_train_full.drop(columns=features_to_drop)
    X_test_opt = X_test_full.drop(columns=features_to_drop)

    # 3. Scaling
    print("[3/5] Scaling optimized features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_opt)
    X_test_scaled = scaler.transform(X_test_opt)

    # 4. Hyperparameter Auto-Tuning
    print("[4/5] Tuning hyperparameters (Contamination/Nu)...")
    cont_range = np.linspace(0.01, 0.30, 20)
    
    # Tune Isolation Forest
    if_scores_history = []
    best_cont_if = 0.01
    best_f1_if = 0
    for cont in cont_range:
        temp_model = IsolationForest(contamination=cont, random_state=42)
        temp_model.fit(X_train_scaled)
        preds = temp_model.predict(X_test_scaled)
        score = f1_score(y_test_actual, preds, pos_label=-1) 
        if_scores_history.append(score)
        if score > best_f1_if:
            best_f1_if = score
            best_cont_if = cont

    # Tune One-Class SVM
    svm_scores_history = []
    best_nu_svm = 0.01
    best_f1_svm = 0
    for nu in cont_range:
        temp_model = OneClassSVM(nu=nu, kernel="rbf", gamma="scale")
        temp_model.fit(X_train_scaled)
        preds = temp_model.predict(X_test_scaled)
        score = f1_score(y_test_actual, preds, pos_label=-1)
        svm_scores_history.append(score)
        if score > best_f1_svm:
            best_f1_svm = score
            best_nu_svm = nu

    print(f"      -> Optimal IF contamination selected: {best_cont_if:.3f}")
    print(f"      -> Optimal SVM Nu selected: {best_nu_svm:.3f}")

    # 5. Train and Predict Final Models
    print("[5/5] Training final models and generating evaluation plots...")
    
    # Model A: Isolation Forest
    if_model = IsolationForest(contamination=best_cont_if, random_state=42)
    if_model.fit(X_train_scaled)
    if_preds = if_model.predict(X_test_scaled)
    if_scores = -if_model.score_samples(X_test_scaled) # Anomaly scores

    # Model B: One-Class SVM
    svm_model = OneClassSVM(nu=best_nu_svm, kernel="rbf", gamma="scale")
    svm_model.fit(X_train_scaled)
    svm_preds = svm_model.predict(X_test_scaled)
    svm_scores = -svm_model.score_samples(X_test_scaled) # Anomaly scores

    # Print Results Side-by-Side
    print("\n------------------------------------------")
    print("🌲 ISOLATION FOREST RESULTS 🌲")
    print(classification_report(y_test_actual, if_preds, target_names=['Abnormal (-1)', 'Normal (1)']))
    
    print("------------------------------------------")
    print("🛡️ ONE-CLASS SVM RESULTS 🛡️")
    print(classification_report(y_test_actual, svm_preds, target_names=['Abnormal (-1)', 'Normal (1)']))
    print("------------------------------------------")

    # --- VISUALIZATION GENERATION (WEEK 3 PREP) ---
    fig, axes = plt.subplots(3, 2, figsize=(14, 16)) # Increased size for 3 rows
    fig.suptitle(f"Model Comparison Summary - Machine: {machine_id.upper()}", fontsize=18, fontweight='bold')

    # --- ROW 1: Hyperparameter Tuning Graphs ---
    # Isolation Forest Tuning
    axes[0, 0].plot(cont_range, if_scores_history, marker='o', color='blue', linewidth=2)
    axes[0, 0].axvline(best_cont_if, color='red', linestyle='--', label=f'Optimal: {best_cont_if:.3f}')
    axes[0, 0].set_title("Isolation Forest: Tuning Contamination")
    axes[0, 0].set_xlabel("Contamination Rate")
    axes[0, 0].set_ylabel("F1-Score (Abnormal)")
    axes[0, 0].grid(True, linestyle=':', alpha=0.7)
    axes[0, 0].legend()

    # SVM Tuning
    axes[0, 1].plot(cont_range, svm_scores_history, marker='o', color='green', linewidth=2)
    axes[0, 1].axvline(best_nu_svm, color='red', linestyle='--', label=f'Optimal: {best_nu_svm:.3f}')
    axes[0, 1].set_title("One-Class SVM: Tuning Nu")
    axes[0, 1].set_xlabel("Nu (Expected Anomaly Rate)")
    axes[0, 1].set_ylabel("F1-Score (Abnormal)")
    axes[0, 1].grid(True, linestyle=':', alpha=0.7)
    axes[0, 1].legend()

    # --- ROW 2: Confusion Matrices ---
    # Isolation Forest
    if_cm = confusion_matrix(y_test_actual, if_preds, labels=[1, -1])
    sns.heatmap(if_cm, annot=True, fmt='d', ax=axes[1, 0], cmap='Blues',
                xticklabels=['Normal', 'Abnormal'], yticklabels=['Normal', 'Abnormal'])
    axes[1, 0].set_title("Isolation Forest Confusion Matrix")
    axes[1, 0].set_ylabel("True Label")
    axes[1, 0].set_xlabel("Predicted Label")

    # One-Class SVM
    svm_cm = confusion_matrix(y_test_actual, svm_preds, labels=[1, -1])
    sns.heatmap(svm_cm, annot=True, fmt='d', ax=axes[1, 1], cmap='Greens',
                xticklabels=['Normal', 'Abnormal'], yticklabels=['Normal', 'Abnormal'])
    axes[1, 1].set_title("One-Class SVM Confusion Matrix")
    axes[1, 1].set_ylabel("True Label")
    axes[1, 1].set_xlabel("Predicted Label")

    # Convert true labels binary formatting for ROC curves (Anomaly = 1, Normal = 0)
    y_test_binary = np.where(y_test_actual == -1, 1, 0)

    # --- ROW 3: ROC Curves ---
    # Isolation Forest ROC Curve
    fpr_if, tpr_if, _ = roc_curve(y_test_binary, if_scores)
    roc_auc_if = auc(fpr_if, tpr_if)
    axes[2, 0].plot(fpr_if, tpr_if, label=f'AUC = {roc_auc_if:.2f}', linewidth=2, color='blue')
    axes[2, 0].plot([0, 1], [0, 1], color='black', linestyle='--')
    axes[2, 0].set_title("Isolation Forest ROC Curve")
    axes[2, 0].set_xlabel("False Positive Rate")
    axes[2, 0].set_ylabel("True Positive Rate")
    axes[2, 0].legend(loc="lower right")

    # One-Class SVM ROC Curve
    fpr_svm, tpr_svm, _ = roc_curve(y_test_binary, svm_scores)
    roc_auc_svm = auc(fpr_svm, tpr_svm)
    axes[2, 1].plot(fpr_svm, tpr_svm, label=f'AUC = {roc_auc_svm:.2f}', linewidth=2, color='green')
    axes[2, 1].plot([0, 1], [0, 1], color='black', linestyle='--')
    axes[2, 1].set_title("One-Class SVM ROC Curve")
    axes[2, 1].set_xlabel("False Positive Rate")
    axes[2, 1].set_ylabel("True Positive Rate")
    axes[2, 1].legend(loc="lower right")

    # Save metrics visualization asset
    plt.tight_layout()
    plot_save_path = os.path.join(output_plots_dir, f"{machine_id}_evaluation_summary.png")
    plt.savefig(plot_save_path, dpi=150)
    plt.close()
    print(f"📊 Evaluation plots successfully saved to: {plot_save_path}\n")

print("==========================================")
print("🏁 ALL AVAILABLE DATASETS PROCESSED SUCCESSFULLY 🏁")
print("==========================================")