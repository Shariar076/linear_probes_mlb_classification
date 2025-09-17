import gc

import json
import pickle
import warnings

import numpy as np
import torch
from einops import rearrange
from sklearn.preprocessing import MultiLabelBinarizer
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


warnings.filterwarnings("ignore")


train_records = json.load(open("medcode/train_records.json", "r"))
test_records = json.load(open("medcode/test_records.json", "r"))
val_records = json.load(open("medcode/val_records.json", "r"))

train_descriptions = [data['DETAIL'] for data in train_records]
test_descriptions = [data['DETAIL'] for data in test_records]
val_descriptions = [data['DETAIL'] for data in val_records]

train_labels = [data['DISCODE'] for data in train_records]
test_labels = [data['DISCODE'] for data in test_records]
val_labels = [data['DISCODE'] for data in val_records]

mlb = MultiLabelBinarizer()
train_encoded_labels = mlb.fit_transform(train_labels)
test_encoded_labels = mlb.transform(test_labels)
val_encoded_labels = mlb.transform(val_labels)
all_labels = mlb.classes_
num_labels = len(all_labels)

# model_name = "epfl-llm/meditron-7b"
model_name = "microsoft/MediPhi-MedCode"
model = AutoModelForCausalLM.from_pretrained(model_name, device_map='cuda:0', torch_dtype=torch.bfloat16,
                                             output_hidden_states=True, output_attentions=False)
tokenizer = AutoTokenizer.from_pretrained(model_name)

# model.config.num_hidden_layers
prompt = tokenizer(train_descriptions[0], return_tensors='pt').to('cuda:0')
output = model(**prompt)
print(output.hidden_states[12].shape)


'''
def extract_attention_head_activations_old(model, prompts, batch_size=2048):
    layers = range(model.config.num_hidden_layers)
    layer_wise_hidden_states_list = []
    count =0 
    for i in tqdm(range(0, len(prompts), batch_size), desc="Processing Prompts"):
        batch_prompts = prompts[i:i+batch_size]    
        for prompt  in tqdm(batch_prompts, desc=f"Batch {int(i/batch_size)}"):
            with torch.no_grad():
                hidden_states = model(**prompt).hidden_states
                layer_wise_hidden_states = [hidden_states[layer].squeeze().detach().float().cpu() for layer in layers]
                layer_wise_hidden_states = torch.stack(layer_wise_hidden_states, dim = 0).squeeze().numpy()
                layer_wise_hidden_states_list.append(layer_wise_hidden_states[:, :, :])
        
        # Force garbage collection every batch
        gc.collect()
    
    features = []
    for layer_wise_hidden_states in layer_wise_hidden_states_list:
        features.append(rearrange([np.array(layer_wise_hidden_states[:,-1,:])], 'b l (h d) -> b l h d', h = model.config.num_attention_heads))
    features = np.stack(features, axis=0)
    return features
'''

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


train_prompts = [tokenizer(text, return_tensors='pt').to('cuda:0') for text in train_descriptions]
train_features = extract_attention_head_activations(model, train_prompts)
del train_prompts
pickle.dump((train_features, train_encoded_labels), 
            open(f"./results_replication/{model_name.replace('/','_')}_train_data.pkl", 'wb'))

test_prompts = [tokenizer(text, return_tensors='pt').to('cuda:0') for text in test_descriptions]
test_features = extract_attention_head_activations(model, test_prompts)
del test_prompts
pickle.dump((test_features, test_encoded_labels), 
            open(f"./results_replication/{model_name.replace('/','_')}_test_data.pkl", 'wb'))

val_prompts = [tokenizer(text, return_tensors='pt').to('cuda:0') for text in val_descriptions]
val_features = extract_attention_head_activations(model, val_prompts)
del val_prompts
pickle.dump((val_features, val_encoded_labels), 
            open(f"./results_replication/{model_name.replace('/','_')}_val_data.pkl", 'wb'))
