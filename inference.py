import gc
import json
import torch
import pickle
import numpy as np
from tqdm.auto import tqdm
from einops import rearrange
from transformers import AutoModelForCausalLM, AutoTokenizer


model_name = "epfl-llm/meditron-7b"
# model_name = "microsoft/MediPhi-MedCode"

model = AutoModelForCausalLM.from_pretrained(model_name, device_map='cuda:0', torch_dtype=torch.bfloat16,
                                             output_hidden_states=True, output_attentions=False)
tokenizer = AutoTokenizer.from_pretrained(model_name)



# Load the trained models
ridge_dict = pickle.load(open(f"./results_replication/{model_name.replace('/','_')}_medical_ridge.pkl", 'rb'))

# Load performance matrices to find best model
test_performance = pickle.load(open(f"./results_replication/{model_name.replace('/','_')}_medical_test_performance.pkl", 'rb'))

best_layer = 25
best_head = 24
# Get the best trained model
best_model = ridge_dict[best_layer][best_head]

# Extract features for new data (replace with your new descriptions)
val_records = json.load(open("medcode/val_records.json", "r"))#[:20]
val_descriptions = [data['DETAIL'] for data in val_records]
val_labels = [data['DISCODE'] for data in val_records]

def extract_attention_head_activations(model, prompts, batch_size=2048):
    layers = range(model.config.num_hidden_layers)
    features_list = []
    
    for i in tqdm(range(0, len(prompts), batch_size), desc="Processing texts"):
        batch_prompts = prompts[i:i+batch_size]
        
        for prompt in batch_prompts:
            with torch.no_grad():
                hidden_states = model(**prompt).hidden_states
                
                last_token_states = []
                for layer in layers:
                    layer_state = hidden_states[layer][:, -1, :].detach().float().cpu() # Remember to check and remove .squeeze() while training the probes
                    last_token_states.append(layer_state)
                
                stacked_states = torch.stack(last_token_states, dim=0).numpy()
                head_features = rearrange(stacked_states, 'b l (h d) -> b l h d', h=model.config.num_attention_heads)
                
                features_list.append(head_features)
                
                # Clear GPU cache
                del prompt, hidden_states, last_token_states, layer_state, stacked_states
                torch.cuda.empty_cache()
        
        # Force garbage collection every batch
        gc.collect()
    
    # Convert to final numpy array
    features = np.stack(features_list, axis=0)
    return features

prompts = [tokenizer(text, return_tensors='pt').to('cuda:0') for text in val_descriptions]
val_features = extract_attention_head_activations(model, prompts)
val_features = val_features.squeeze(2)  # Remove extra dimension

# Extract features for the best layer-head combination
X_new = val_features[:, best_layer, best_head, :]

# Make predictions
predictions = best_model.predict(X_new)
prediction_scores = np.zeros((X_new.shape[0], len(best_model.estimators_)))
for j, estimator in enumerate(best_model.estimators_):
    prediction_scores[:, j] = estimator.predict(X_new)

# Convert predictions back to discipline names (assuming you have discipline names)
discipline_names = {1: 'Allergy of Medication', 2: 'Anesthesiology', 3: 'Cardiovascular Medicine', 4: 'Childhood Disease History', 5: 'Dental Medicine', 6: 'Dermatology', 7: 'Emergency Medicine', 8: 'Endocrinology', 9: 'Gastroenterology', 10: 'Genetics', 11: 'Hematology and Oncology', 13: 'Immunization History', 15: 'Infectious Disease', 16: 'General Medicine', 17: 'Medical Procedure', 18: 'Neonatology', 19: 'Nephrology', 20: 'Neurology', 21: 'Obstetrics and Gynecology', 22: 'Ophthalmology', 23: 'Orthopedics', 24: 'Otorhinolaryngology', 25: 'Pathology and Laboratory', 26: 'Pediatrics', 28: 'Prosthetic Device', 29: 'Psychiatry', 30: 'Pulmonology', 31: 'Radiology', 32: 'Rehabilitation Medicine', 33: 'Rheumatology', 34: 'Social History', 35: 'Surgical Procedure', 36: 'Genitourinary Medicine', 37: 'Immunology and Allergy', 38: 'Prescription and/or Medication'}

# # Show results for each description
# for i, desc in enumerate(val_descriptions):
#     print(f"\nDescription {i+1}: {desc}, True Discipline Names: {[discipline_names[x] for x in val_labels[i]]}")
    
#     # Get top-5 highest scoring disciplines
#     top_5_indices = np.argsort(prediction_scores[i])[-5:][::-1]  # Top 5 in descending order
#     print("Top 5 predicted disciplines:")
#     for rank, idx in enumerate(top_5_indices):
#         score = prediction_scores[i, idx]
#         print(f"{rank+1}. {list(discipline_names.values())[idx]}: {score:.4f}")
    
#     # Also show disciplines with positive scores (likely relevant)
#     positive_scores = [(j, prediction_scores[i, j]) for j in range(len(discipline_names)) if prediction_scores[i, j] > 0]
#     positive_scores.sort(key=lambda x: x[1], reverse=True)
    
#     print(f"All disciplines with positive scores ({len(positive_scores)} total):")
#     for idx, score in positive_scores:  # Show all
#         print(f"  {list(discipline_names.values())[idx]}: {score:.4f}")

# Initialize counters
total_samples = len(val_descriptions)
top_5_hits = 0
positive_score_hits = 0
total_true_labels = 0

# Track detailed metrics
top_5_precision_sum = 0
top_5_recall_sum = 0
positive_precision_sum = 0 
positive_recall_sum = 0

for i in range(total_samples):
    # Get true discipline indices (convert from discipline_names keys to 0-based indices)
    true_disciplines = set(val_labels[i])
    true_discipline_indices = set()
    for true_disc in true_disciplines:
        # Find the index in the discipline_names values
        for idx, (key, name) in enumerate(discipline_names.items()):
            if key == true_disc:
                true_discipline_indices.add(idx)
                break
    
    total_true_labels += len(true_discipline_indices)
    
    # TOP-5 PREDICTIONS
    top_5_indices = set(np.argsort(prediction_scores[i])[-5:][::-1])
    
    # Calculate hits for top-5
    top_5_correct = len(true_discipline_indices.intersection(top_5_indices))
    top_5_hits += top_5_correct
    
    # Top-5 precision and recall for this sample
    top_5_precision = top_5_correct / 5 if len(top_5_indices) > 0 else 0
    top_5_recall = top_5_correct / len(true_discipline_indices) if len(true_discipline_indices) > 0 else 0
    top_5_precision_sum += top_5_precision
    top_5_recall_sum += top_5_recall
    
    # POSITIVE SCORE PREDICTIONS
    positive_indices = set([j for j in range(len(discipline_names)) if prediction_scores[i, j] > 0])
    
    # Calculate hits for positive scores
    positive_correct = len(true_discipline_indices.intersection(positive_indices))
    positive_score_hits += positive_correct
    
    # Positive score precision and recall for this sample
    positive_precision = positive_correct / len(positive_indices) if len(positive_indices) > 0 else 0
    positive_recall = positive_correct / len(true_discipline_indices) if len(true_discipline_indices) > 0 else 0
    positive_precision_sum += positive_precision
    positive_recall_sum += positive_recall

# Calculate overall metrics
print("=== PERFORMANCE METRICS ===\n")

# Top-5 Performance
top_5_avg_precision = top_5_precision_sum / total_samples
top_5_avg_recall = top_5_recall_sum / total_samples
top_5_f1 = 2 * (top_5_avg_precision * top_5_avg_recall) / (top_5_avg_precision + top_5_avg_recall) if (top_5_avg_precision + top_5_avg_recall) > 0 else 0

print("TOP-5 PREDICTIONS:")
print(f"  Average Precision: {top_5_avg_precision:.4f}")
print(f"  Average Recall: {top_5_avg_recall:.4f}")
print(f"  F1-Score: {top_5_f1:.4f}")
print(f"  Total Correct Predictions: {top_5_hits}/{total_true_labels} ({top_5_hits/total_true_labels*100:.1f}%)")

# Positive Score Performance  
positive_avg_precision = positive_precision_sum / total_samples
positive_avg_recall = positive_recall_sum / total_samples
positive_f1 = 2 * (positive_avg_precision * positive_avg_recall) / (positive_avg_precision + positive_avg_recall) if (positive_avg_precision + positive_avg_recall) > 0 else 0

print("\nPOSITIVE SCORE PREDICTIONS:")
print(f"  Average Precision: {positive_avg_precision:.4f}")
print(f"  Average Recall: {positive_avg_recall:.4f}")
print(f"  F1-Score: {positive_f1:.4f}")
print(f"  Total Correct Predictions: {positive_score_hits}/{total_true_labels} ({positive_score_hits/total_true_labels*100:.1f}%)")

# Additional useful metrics
avg_positive_predictions = np.mean([sum(1 for score in prediction_scores[i] if score > 0) for i in range(total_samples)])
avg_true_labels = total_true_labels / total_samples

print(f"\n=== ADDITIONAL STATS ===")
print(f"Average number of positive predictions per sample: {avg_positive_predictions:.1f}")
print(f"Average number of true labels per sample: {avg_true_labels:.1f}")
print(f"Total samples evaluated: {total_samples}")