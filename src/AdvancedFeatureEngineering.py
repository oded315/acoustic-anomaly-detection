import os
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.metrics import classification_report, f1_score, confusion_matrix, roc_curve, auc

print("==========================================")
print("🏭 DYNAMIC MULTI-MACHINE AUTOMATED ML PIPELINE 🏭")
print("==========================================")

# Ensure output directory for plots exists
output_plots_dir = './plots'
os.makedirs(output_plots_dir, exist_ok=True)

# Find all available training feature files in the dataset directory
dataset_dir = './dataset'
train_files = glob.glob(os.path.join(dataset_dir, '*_train_features.csv'))

if not train_files:
    print(f"❌ Error: No training feature files found in {dataset_dir}")
    print("Please ensure your pre-processed CSV files are placed in the dataset folder.")
    exit()

print(f"🔍 Detected {len(train_files)} machine dataset(s) locally. Starting pipeline...\n")

# Process each available machine type dynamically
for train_path in train_files:
    # Extract machine identifier from filename (e.g., 'fan_id00')
    filename = os.path.basename(train_path)
    machine_id = filename.replace('_train_features.csv', '')
    test_path = os.path.join(dataset_dir, f"{machine_id}_test_features.csv")
    
    if not os.path.exists(test_path):
        print(f"⚠️ Warning: Test file for {machine_id} missing. Skipping...")
        continue
        
    print(f"\n==========================================")
    # Target name uppercase for display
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

    # 4. Hyperparameter Auto-Tuning (Isolation Forest)
    print("[4/5] Tuning contamination hyperparameter...")
    best_contamination = 0.01
    best_score = 0

    for cont in np.linspace(0.01, 0.30, 20):
        temp_model = IsolationForest(contamination=cont, random_state=42)
        temp_model.fit(X_train_scaled)
        preds = temp_model.predict(X_test_scaled)
        score = f1_score(y_test_actual, preds, pos_label=-1) 
        
        if score > best_score:
            best_score = score
            best_contamination = cont

    print(f"      -> Optimal contamination selected: {best_contamination:.3f}")

    # 5. Train and Predict Final Models
    print("[5/5] Training final models and generating evaluation plots...")
    
    # Model A: Isolation Forest
    if_model = IsolationForest(contamination=best_contamination, random_state=42)
    if_model.fit(X_train_scaled)
    if_preds = if_model.predict(X_test_scaled)
    if_scores = -if_model.score_samples(X_test_scaled) # Anomaly scores

    # Model B: One-Class SVM
    svm_model = OneClassSVM(nu=best_contamination, kernel="rbf", gamma="scale")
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
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    fig.suptitle(f"Model Comparison Summary - Machine: {machine_id.upper()}", fontsize=16, fontweight='bold')

    # Plot 1: Isolation Forest Confusion Matrix
    if_cm = confusion_matrix(y_test_actual, if_preds, labels=[1, -1])
    sns.heatmap(if_cm, annot=True, fmt='d', ax=axes[0, 0], cmap='Blues',
                xticklabels=['Normal', 'Abnormal'], yticklabels=['Normal', 'Abnormal'])
    axes[0, 0].set_title("Isolation Forest Confusion Matrix")
    axes[0, 0].set_ylabel("True Label")
    axes[0, 0].set_xlabel("Predicted Label")

    # Plot 2: One-Class SVM Confusion Matrix
    svm_cm = confusion_matrix(y_test_actual, svm_preds, labels=[1, -1])
    sns.heatmap(svm_cm, annot=True, fmt='d', ax=axes[0, 1], cmap='Greens',
                xticklabels=['Normal', 'Abnormal'], yticklabels=['Normal', 'Abnormal'])
    axes[0, 1].set_title("One-Class SVM Confusion Matrix")
    axes[0, 1].set_ylabel("True Label")
    axes[0, 1].set_xlabel("Predicted Label")

    # Convert true labels binary formatting for ROC curves (Anomaly = 1, Normal = 0)
    y_test_binary = np.where(y_test_actual == -1, 1, 0)

    # Plot 3: Isolation Forest ROC Curve
    fpr_if, tpr_if, _ = roc_curve(y_test_binary, if_scores)
    roc_auc_if = auc(fpr_if, tpr_if)
    axes[1, 0].plot(fpr_if, tpr_if, label=f'AUC = {roc_auc_if:.2f}', linewidth=2)
    axes[1, 0].plot([0, 1], [0, 1], 'k--', linestyle='--')
    axes[1, 0].set_title("Isolation Forest ROC Curve")
    axes[1, 0].set_xlabel("False Positive Rate")
    axes[1, 0].set_ylabel("True Positive Rate")
    axes[1, 0].legend(loc="lower right")

    # Plot 4: One-Class SVM ROC Curve
    fpr_svm, tpr_svm, _ = roc_curve(y_test_binary, svm_scores)
    roc_auc_svm = auc(fpr_svm, tpr_svm)
    axes[1, 1].plot(fpr_svm, tpr_svm, label=f'AUC = {roc_auc_svm:.2f}', linewidth=2, color='green')
    axes[1, 1].plot([0, 1], [0, 1], 'k--')
    axes[1, 1].set_title("One-Class SVM ROC Curve")
    axes[1, 1].set_xlabel("False Positive Rate")
    axes[1, 1].set_ylabel("True Positive Rate")
    axes[1, 1].legend(loc="lower right")

    # Save metrics visualization asset
    plt.tight_layout()
    plot_save_path = os.path.join(output_plots_dir, f"{machine_id}_evaluation_summary.png")
    plt.savefig(plot_save_path, dpi=150)
    plt.close()
    print(f"📊 Evaluation plots successfully saved to: {plot_save_path}\n")

print("==========================================")
print("🏁 ALL AVAILABLE DATASETS PROCESSED SUCCESSFULLY 🏁")
print("==========================================")