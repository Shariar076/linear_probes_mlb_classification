import pickle
import numpy as np
from tqdm.auto import tqdm
from sklearn.linear_model import Ridge
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import f1_score
import matplotlib.pyplot as plt
import seaborn as sns

model_name = "epfl-llm/meditron-7b"
# model_name = "microsoft/MediPhi-MedCode"
num_attention_heads=32
num_hidden_layers=32
# Load your prepared data
train_features, train_encoded_labels = pickle.load(open(f"./results_replication/{model_name.replace('/','_')}_train_data.pkl", 'rb'))
test_features, test_encoded_labels = pickle.load(open(f"./results_replication/{model_name.replace('/','_')}_test_data.pkl", 'rb'))
val_features, val_encoded_labels = pickle.load(open(f"./results_replication/{model_name.replace('/','_')}_val_data.pkl", 'rb'))

# Remove the extra dimension (squeeze out the '1' dimension)
train_features = train_features.squeeze(2)  # (98230, 32, 1, 32, 128) -> (98230, 32, 32, 128)
test_features = test_features.squeeze(2)    # (17015, 32, 1, 32, 128) -> (17015, 32, 32, 128)
val_features = val_features.squeeze(2)      # (16996, 32, 1, 32, 128) -> (16996, 32, 32, 128)

print(f"Train features shape: {train_features.shape}")
print(f"Test features shape: {test_features.shape}")  
print(f"Val features shape: {val_features.shape}")
print(f"Train labels shape: {train_encoded_labels.shape}")

# Initialize performance tracking
test_performance = np.zeros((num_hidden_layers, num_attention_heads))
val_performance = np.zeros((num_hidden_layers, num_attention_heads))

ridge_dict = {}

for i in tqdm(range(num_hidden_layers), desc="Processing layers"):
    ridge_dict[i] = {}
    for j in tqdm(range(num_attention_heads), desc=f"Layer {i} heads", leave=False):
        
        # Extract features for this specific layer and head
        X_train = train_features[:, i, j, :]  # [n_train_samples, head_dim]
        X_test = test_features[:, i, j, :]    # [n_test_samples, head_dim]  
        X_val = val_features[:, i, j, :]      # [n_val_samples, head_dim]
        
        # Multi-label targets
        y_train = train_encoded_labels        # [n_train_samples, n_classes]
        y_test = test_encoded_labels          # [n_test_samples, n_classes]
        y_val = val_encoded_labels            # [n_val_samples, n_classes]
        
        # Multi-label Ridge classifier (one classifier per label)
        ridge_model = OneVsRestClassifier(
            Ridge(alpha=1, fit_intercept=False, random_state=42)
        )
        ridge_model.fit(X_train, y_train)
        
        # Store trained model
        ridge_dict[i][j] = ridge_model
        
        # Evaluate on test set
        y_test_pred = ridge_model.predict(X_test)
        test_f1 = f1_score(y_test, y_test_pred, average='macro', zero_division=0)
        test_performance[i, j] = test_f1
        
        # Evaluate on validation set  
        y_val_pred = ridge_model.predict(X_val)
        val_f1 = f1_score(y_val, y_val_pred, average='macro', zero_division=0)
        val_performance[i, j] = val_f1

# Save results
pickle.dump(test_performance, open(f"./results_replication/{model_name.replace('/','_')}_medical_test_performance.pkl", 'wb'))
pickle.dump(val_performance, open(f"./results_replication/{model_name.replace('/','_')}_medical_val_performance.pkl", 'wb'))
pickle.dump(ridge_dict, open(f"./results_replication/{model_name.replace('/','_')}_medical_ridge.pkl", 'wb'))

print(f"Test performance matrix shape: {test_performance.shape}")
print(f"Val performance matrix shape: {val_performance.shape}")

# Find best performing layer-head combinations
best_test_layer, best_test_head = np.unravel_index(test_performance.argmax(), test_performance.shape)
best_val_layer, best_val_head = np.unravel_index(val_performance.argmax(), val_performance.shape)

print(f"Best test performance: Layer {best_test_layer}, Head {best_test_head} (F1: {test_performance.max():.4f})")
print(f"Best val performance: Layer {best_val_layer}, Head {best_val_head} (F1: {val_performance.max():.4f})")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))

# Test performance heatmap
sns.heatmap(test_performance, annot=True, fmt='.3f', cmap='viridis', ax=ax1)
ax1.set_title('Test Set: Multi-Label Classification Performance by Layer and Head')
ax1.set_xlabel('Attention Head')
ax1.set_ylabel('Layer')

# Validation performance heatmap  
sns.heatmap(val_performance, annot=True, fmt='.3f', cmap='viridis', ax=ax2)
ax2.set_title('Validation Set: Multi-Label Classification Performance by Layer and Head')
ax2.set_xlabel('Attention Head')
ax2.set_ylabel('Layer')

plt.tight_layout()
plt.savefig(f"./results_replication/{model_name.replace('/','_')}_medical_heatmaps.png", dpi=300, bbox_inches='tight')
plt.show()

# Optional: Per-discipline performance analysis
if hasattr(train_encoded_labels, 'classes_'):  # If using MultiLabelBinarizer
    discipline_names = train_encoded_labels.classes_
elif 'mlb' in globals():  # If mlb is defined elsewhere
    discipline_names = mlb.classes_  
else:
    discipline_names = [f"Class_{i+1}" for i in range(train_encoded_labels.shape[1])]

print(f"\nAnalyzing performance for {len(discipline_names)} disciplines...")

# Calculate per-discipline performance for best layer-head combination
best_model = ridge_dict[best_test_layer][best_test_head]
X_test_best = test_features[:, best_test_layer, best_test_head, :]
y_test_pred_best = best_model.predict(X_test_best)

print(f"\nPer-discipline performance (Layer {best_test_layer}, Head {best_test_head}):")
for class_idx, discipline in enumerate(discipline_names):
    if test_encoded_labels[:, class_idx].sum() > 0:  # Only if this class appears in test set
        f1 = f1_score(test_encoded_labels[:, class_idx], y_test_pred_best[:, class_idx], zero_division=0)
        print(f"{discipline:20s}: F1 = {f1:.3f}")

print(f"\nResults saved to ./results_replication/ with prefix: {model_name.replace('/','_')}_medical_*")