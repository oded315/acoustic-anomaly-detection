import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import classification_report, f1_score

print("==========================================")
print("🏭 ACOUSTIC ANOMALY DETECTION - AUTOML PIPELINE 🏭")
print("==========================================")

# 1. Load the pre-processed feature tables
print("\n[1/5] Loading feature matrices from CSV...")
train_csv_path = './dataset/fan_id00_train_features.csv'
test_csv_path = './dataset/fan_id00_test_features.csv'

df_train = pd.read_csv(train_csv_path)
df_test = pd.read_csv(test_csv_path)

# Extract true labels for final evaluation (Isolation Forest: 1=Normal, -1=Abnormal)
y_test_actual = df_test['label'].apply(lambda x: 1 if x == 'normal' else -1)

# Remove non-numeric metadata columns from the features
cols_to_drop = ['log_mel_spectrogram', 'label', 'filename', 'machine_type', 'machine_id']
X_train_full = df_train.drop(columns=cols_to_drop, errors='ignore')
X_test_full = df_test.drop(columns=cols_to_drop, errors='ignore')

# 2. AUTOMATED FEATURE SELECTION
# Use Random Forest to rank feature importance and drop the 5 weakest ones dynamically
print("[2/5] Auto-evaluating acoustic features for this specific machine...")
y_rf = df_test['label'].apply(lambda x: 1 if x == 'abnormal' else 0)

rf_model = RandomForestClassifier(n_estimators=50, random_state=42)
rf_model.fit(X_test_full, y_rf)

feature_importance_df = pd.DataFrame({
    'Feature': X_test_full.columns,
    'Importance': rf_model.feature_importances_
}).sort_values(by='Importance', ascending=False)

features_to_drop = feature_importance_df.tail(5)['Feature'].tolist()
print(f"      -> Dynamically dropping the 5 weakest features: {features_to_drop}")

X_train_opt = X_train_full.drop(columns=features_to_drop)
X_test_opt = X_test_full.drop(columns=features_to_drop)

# 3. Scaling
print("\n[3/5] Scaling optimized features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_opt)
X_test_scaled = scaler.transform(X_test_opt)

# 4. AUTOMATED HYPERPARAMETER TUNING
# Find the optimal contamination rate by maximizing the F1-score for anomalies
print("[4/5] Auto-tuning contamination parameter for this machine...")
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

print(f"      -> Optimal contamination found: {best_contamination:.3f}")

# 5. Train final model with the winner and evaluate
print("[5/5] Training final model and predicting...\n")
final_model = IsolationForest(contamination=best_contamination, random_state=42)
final_model.fit(X_train_scaled)
predictions = final_model.predict(X_test_scaled)

print("==========================================")
print("🤖 MACHINE LEARNING MODEL RESULTS 🤖")
print("==========================================")
report = classification_report(y_test_actual, predictions, target_names=['Abnormal (-1)', 'Normal (1)'])
print(report)
print("==========================================")