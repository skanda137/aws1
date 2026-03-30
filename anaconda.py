# ==========================================
# 1. Import Libraries
# ==========================================
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

# ==========================================
# 2. Load and Clean Dataset
# ==========================================
# The file has mixed space and comma delimiters. 
# We use a regex separator to capture both.
data = pd.read_csv("final_merged_file.csv", sep=r'[,\s]+', engine='python', header=None)

# ------------------------------------------
# REMOVE DUPLICATES
# ------------------------------------------
before = data.shape[0]
data = data.drop_duplicates()
after = data.shape[0]

print(f"Duplicates removed: {before - after}")
print(f"Rows remaining: {after}")

# Replace '?' with NaN and convert all to numeric
data = data.replace('?', np.nan).apply(pd.to_numeric, errors='coerce')

# IMPORTANT: In this specific merged dataset, Column 5 is the actual target (num).
# Column 34 (the last one) is 'thal' and does not contain class 0.
target_col_index = 5 

# Drop rows where the target is missing
data = data.dropna(subset=[target_col_index])

# Drop columns that are entirely NaN or constant
data = data.dropna(axis=1, how='all')
data = data.loc[:, data.nunique() > 1]

print(f"Cleaned dataset shape: {data.shape}")

# ==========================================
# 3. Split Features & Target
# ==========================================
X = data.drop(columns=[target_col_index])
y = data[target_col_index]

# Convert to binary classification (0 = No Disease, 1 = Disease)
y = (y > 0).astype(int)

print("Target distribution:\n", y.value_counts())

# ==========================================
# 4. Feature Scaling
# ==========================================
X = X.fillna(X.median())

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ==========================================
# 5. Train Test Split
# ==========================================
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, stratify=y, random_state=42
)

# ==========================================
# 6. Base Models
# ==========================================
rf = RandomForestClassifier(n_estimators=500, random_state=42)
xgb = XGBClassifier(n_estimators=500, learning_rate=0.01, eval_metric="logloss", random_state=42)
lgb = LGBMClassifier(n_estimators=500, learning_rate=0.01, verbosity=-1)
cat = CatBoostClassifier(iterations=500, learning_rate=0.01, verbose=0)
svm = SVC(probability=True, random_state=42)

# ==========================================
# 7. Train Base Models
# ==========================================
rf.fit(X_train, y_train)
xgb.fit(X_train, y_train)
lgb.fit(X_train, y_train)
cat.fit(X_train, y_train)
svm.fit(X_train, y_train)

# ==========================================
# 8. Generate Meta Features
# ==========================================
meta_train = np.column_stack([
    m.predict_proba(X_train)[:, 1] for m in [rf, xgb, lgb, cat, svm]
])

meta_test = np.column_stack([
    m.predict_proba(X_test)[:, 1] for m in [rf, xgb, lgb, cat, svm]
])

# ==========================================
# 9. Convert to Torch Tensors
# ==========================================
X_meta_train = torch.tensor(meta_train, dtype=torch.float32)
y_meta_train = torch.tensor(y_train.values, dtype=torch.float32).view(-1, 1)

X_meta_test = torch.tensor(meta_test, dtype=torch.float32)
y_meta_test = torch.tensor(y_test.values, dtype=torch.float32).view(-1, 1)

# ==========================================
# 10. MetaNet Definition
# ==========================================
class MetaNet(nn.Module):
    def __init__(self, input_size):
        super(MetaNet, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_size, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.model(x)

model = MetaNet(input_size=meta_train.shape[1])

criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# ==========================================
# 11. Train MetaNet
# ==========================================
for epoch in range(300):
    
    optimizer.zero_grad()
    
    outputs = model(X_meta_train)
    
    loss = criterion(outputs, y_meta_train)
    
    loss.backward()
    
    optimizer.step()
    
    if epoch % 50 == 0:
        print(f"Epoch {epoch} Loss {loss.item():.4f}")

# ==========================================
# 12. Evaluate Model
# ==========================================
with torch.no_grad():
    
    probs = model(X_meta_test).numpy()
    
    preds_class = (probs > 0.5).astype(int)

print("\nMetaNet Results")
print("Accuracy:", accuracy_score(y_test, preds_class))
print("ROC-AUC:", roc_auc_score(y_test, probs))

print("\nClassification Report:\n", classification_report(y_test, preds_class))
