# pipeline.py
"""
Comprehensive ML pipeline for Heart Disease UCI dataset
"""
import os
import numpy as np
import pandas as pd

cols = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
    "exang", "oldpeak", "slope", "ca", "thal", "num"
]

df = pd.read_csv("data/processed.cleveland.data", names=cols)

# Replace missing values ("?") with NaN
df = df.replace("?", np.nan)

# Save as CSV
df.to_csv("data/heart_disease.csv", index=False)

import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV, cross_val_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectFromModel, RFE, SelectKBest, chi2
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             classification_report, roc_curve, roc_auc_score, confusion_matrix)
from sklearn.cluster import KMeans, AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

########################
# 1) Load dataset
########################

def load_data(path='data/heart_disease.csv'):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Expected dataset at {path}. Please place CSV there.")
    df = pd.read_csv(path)
    print("Loaded dataset with shape:", df.shape)
    return df

df = load_data()

# try to detect target column
possible_targets = ['target', 'num', 'diagnosis', 'heart_disease', 'disease']
target_col = None
for c in possible_targets:
    if c in df.columns:
        target_col = c
        break
if target_col is None:
    raise ValueError("Could not detect label column. Ensure your CSV has column named 'target' or 'num' or 'diagnosis' etc.")

print("Detected target column:", target_col)
y = df[target_col].copy()
X = df.drop(columns=[target_col])

# some versions label disease 0=absent, 1=present or 0=absent, 1-4 severity -> make binary
if y.nunique() > 2:
    print("Converting multi-class target to binary (0 vs >0).")
    y = (y > 0).astype(int)

########################
# 2) Preprocessing / EDA
########################

# simple EDA: show basic stats and missing values
print("\n=== BASIC EDA ===")
print(df.describe(include='all').T)
print("\nMissing values per column:\n", df.isna().sum())

# split numeric vs categorical
numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
categorical_features = X.select_dtypes(exclude=[np.number]).columns.tolist()
print(f"\nNumeric features ({len(numeric_features)}): {numeric_features}")
print(f"Categorical features ({len(categorical_features)}): {categorical_features}")

# Build transformers
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_transformer, numeric_features),
    ('cat', categorical_transformer, categorical_features)
], remainder='drop')

# Split once (use stratify to keep class balance)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

print("\nTrain/test sizes:", X_train.shape, X_test.shape)

########################
# 3) Fit preprocessing & inspect transformed feature names
########################

# fit preprocessor so we can inspect transformed feature names
preprocessor.fit(X_train)

# get transformed feature names (numeric + onehot names)
num_names = numeric_features
cat_names = []
if len(categorical_features) > 0:
    ohe = preprocessor.named_transformers_['cat'].named_steps['onehot']
    cat_names = list(ohe.get_feature_names_out(categorical_features))
feature_names = num_names + cat_names
print("\nTransformed feature count:", len(feature_names))

# transform train for model-based feature selection & PCA
X_train_proc = preprocessor.transform(X_train)
X_test_proc = preprocessor.transform(X_test)  # for final evaluation

########################
# 4) PCA (dimensionality reduction)
########################

pca = PCA(n_components=0.95, random_state=RANDOM_STATE)  # keep 95% variance
pca.fit(X_train_proc)
explained = pca.explained_variance_ratio_
cum_explained = np.cumsum(explained)
print("\nPCA: number of components to retain 95% variance:", pca.n_components_)

# Plot cumulative variance
plt.figure(figsize=(6,4))
plt.plot(cum_explained, marker='o')
plt.xlabel('Principal component index')
plt.ylabel('Cumulative explained variance')
plt.title('PCA - cumulative explained variance')
plt.grid(True)
plt.tight_layout()
plt.savefig('outputs/pca_cumulative_variance.png')
plt.close()

# PCA-transformed datasets (optional use)
X_train_pca = pca.transform(X_train_proc)
X_test_pca = pca.transform(X_test_proc)

########################
# 5) Feature selection
########################

# 5.1: Feature importance from RandomForest
rf_fs = RandomForestClassifier(random_state=RANDOM_STATE, n_estimators=200)
rf_fs.fit(X_train_proc, y_train)
importances = rf_fs.feature_importances_

# create DataFrame of feature importances
fi_df = pd.DataFrame({'feature': feature_names, 'importance': importances})
fi_df = fi_df.sort_values('importance', ascending=False).reset_index(drop=True)
print("\nTop 10 features by RandomForest importance:\n", fi_df.head(10))

# 5.2: RFE (Recursive Feature Elimination) with Logistic Regression
lr = LogisticRegression(max_iter=2000, solver='liblinear')
rfe = RFE(estimator=lr, n_features_to_select=min(10, X_train_proc.shape[1]), step=1)
rfe.fit(X_train_proc, y_train)
rfe_support = rfe.get_support()
rfe_selected = [f for f, s in zip(feature_names, rfe_support) if s]
print("\nRFE selected features:", rfe_selected)

# 5.3: Chi-square test (requires non-negative values) -> we do MinMax scaling first
minmax = MinMaxScaler()
X_train_minmax = minmax.fit_transform(X_train_proc)
chi2_selector = SelectKBest(score_func=chi2, k=min(10, X_train_minmax.shape[1]))
chi2_selector.fit(X_train_minmax, y_train)
chi2_support = chi2_selector.get_support()
chi2_selected = [f for f, s in zip(feature_names, chi2_support) if s]
print("\nChi2 selected features (after MinMax):", chi2_selected)

# Combine selections: keep features that appear in at least two methods
from collections import Counter
candidates = list(fi_df.head(20)['feature']) + rfe_selected + chi2_selected
counts = Counter(candidates)
selected_features = [f for f, c in counts.items() if c >= 2]
print("\nFinal selected features (appearing in >=2 methods):", selected_features)

# If you want final reduced X, build a pipeline that selects those columns before modeling
# We'll create a mask to filter transformed columns by name
selected_indices = [feature_names.index(f) for f in selected_features if f in feature_names]

########################
# 6) Supervised learning (train & evaluate models)
########################

def evaluate_model(name, pipeline, X_train, y_train, X_test, y_test):
    print("\n---", name, "---")
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    try:
        y_proba = pipeline.predict_proba(X_test)[:, 1]
    except Exception:
        # fallback to decision_function if predict_proba not available
        y_proba = pipeline.decision_function(X_test)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Precision:", precision_score(y_test, y_pred))
    print("Recall:", recall_score(y_test, y_pred))
    print("F1:", f1_score(y_test, y_pred))
    print("AUC:", roc_auc_score(y_test, y_proba))
    print("Classification report:\n", classification_report(y_test, y_pred))
    # ROC curve (save plot)
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.figure(figsize=(5,4))
    plt.plot(fpr, tpr, label=f'{name} (AUC={roc_auc_score(y_test, y_proba):.3f})')
    plt.plot([0,1], [0,1], '--')
    plt.xlabel('FPR'); plt.ylabel('TPR'); plt.title(f'ROC - {name}')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'outputs/roc_{name}.png')
    plt.close()

# Build pipelines (preprocessor + classifier)
models = {
    'LogisticRegression': Pipeline([
        ('pre', preprocessor),
        ('clf', LogisticRegression(max_iter=2000, solver='liblinear', random_state=RANDOM_STATE))
    ]),
    'DecisionTree': Pipeline([
        ('pre', preprocessor),
        ('clf', DecisionTreeClassifier(random_state=RANDOM_STATE))
    ]),
    'RandomForest': Pipeline([
        ('pre', preprocessor),
        ('clf', RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE))
    ]),
    'SVM': Pipeline([
        ('pre', preprocessor),
        ('clf', SVC(probability=True, random_state=RANDOM_STATE))
    ])
}

for name, pipe in models.items():
    evaluate_model(name, pipe, X_train, y_train, X_test, y_test)

########################
# 7) Unsupervised learning - Clustering
########################

# Use scaled numeric data (preprocessor numeric part + encoded categorical) -> reuse X_train_proc (already standardized numeric + OHE not scaled).
# We'll MinMax-scale the full transformed matrix for clustering
scaler_for_cluster = MinMaxScaler()
X_all_proc = preprocessor.transform(X)      # transform full dataset
X_all_scaled = scaler_for_cluster.fit_transform(X_all_proc)

# 7.1 KMeans: elbow method to determine K
inertias = []
K_range = range(1, 9)
for k in K_range:
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    km.fit(X_all_scaled)
    inertias.append(km.inertia_)

plt.figure(figsize=(6,4))
plt.plot(K_range, inertias, marker='o')
plt.xlabel('k'); plt.ylabel('Inertia'); plt.title('Elbow method for KMeans')
plt.tight_layout()
plt.savefig('outputs/kmeans_elbow.png')
plt.close()

# choose a K (we'll pick 2 if binary heart disease)
k = 2
kmeans = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=20)
cluster_labels = kmeans.fit_predict(X_all_scaled)

# compare clusters with actual labels
ct = pd.crosstab(cluster_labels, y, rownames=['cluster'], colnames=['disease'])
print("\nKMeans clusters vs disease counts:\n", ct)

# 7.2 Hierarchical clustering (dendrogram) - on a sample (dendrogram becomes large)
sample_idx = np.random.choice(range(X_all_scaled.shape[0]), size=min(150, X_all_scaled.shape[0]), replace=False)
Z = linkage(X_all_scaled[sample_idx], method='ward')
plt.figure(figsize=(8,4))
dendrogram(Z, truncate_mode='lastp', p=12)
plt.title('Hierarchical Clustering Dendrogram (sample)')
plt.tight_layout()
plt.savefig('outputs/dendrogram_sample.png')
plt.close()

########################
# 8) Hyperparameter tuning
########################

# Example: GridSearch on RandomForest pipeline
rf_pipeline = Pipeline([('pre', preprocessor), ('clf', RandomForestClassifier(random_state=RANDOM_STATE))])
param_grid = {
    'clf__n_estimators': [50, 100, 200],
    'clf__max_depth': [None, 5, 10],
    'clf__min_samples_split': [2, 5, 10]
}
grid = GridSearchCV(rf_pipeline, param_grid, cv=5, scoring='roc_auc', n_jobs=-1, verbose=1)
grid.fit(X_train, y_train)
print("\nBest params (RF GridSearch):", grid.best_params_)
print("Best CV ROC AUC:", grid.best_score_)
best_rf = grid.best_estimator_
evaluate_model("RandomForest_GridSearchBest", best_rf, X_train, y_train, X_test, y_test)

########################
# 9) Save the best model & pipeline
########################

# choose final model (here we saved best_rf from gridsearch)
os.makedirs('models', exist_ok=True)
joblib.dump(best_rf, 'models/final_model.pkl')
print("\nSaved final model to models/final_model.pkl")

# Save feature importance table & selection lists
fi_df.to_csv('outputs/feature_importances.csv', index=False)
with open('outputs/selected_features.txt', 'w') as fh:
    fh.write('\n'.join(selected_features))

print("\nPipeline complete. Outputs and plots saved in outputs/ directory.")
