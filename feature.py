
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
import pandas as pd
from tqdm import tqdm
import os

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load model directly
tokenizer = AutoTokenizer.from_pretrained("hkqiu/PolyNC")
model = AutoModelForSeq2SeqLM.from_pretrained("hkqiu/PolyNC").to(device)

df = pd.read_csv('./train.csv')

data_dir = './data-PolyNC'

os.makedirs(data_dir, exist_ok=True)

results = []

df_tg = df.dropna(subset=['Tg'])

for index, data in tqdm(df_tg[['id', 'SMILES', 'Tg']].iterrows()):
    result = {}
    result['id'] = data.id
    result['SMILES'] = data.SMILES
    result['Tg'] = data.Tg

    batch = tokenizer(data.SMILES, return_tensors="pt")

    batch['decode_input_ids'] = batch['input_ids']

    with torch.no_grad(): # Disable gradient calculation for inference
        outputs = model(
            decoder_input_ids=batch['input_ids'].to(device), 
            attention_mask=batch['attention_mask'].to(device),
            input_ids=batch['decode_input_ids'].to(device),
            output_hidden_states=True
        )

        result['features'] = outputs.encoder_last_hidden_state[0].cpu().numpy()
    results.append(result)

# results
# Save results
filepath = os.path.join(data_dir, "Tg.json")
pd.DataFrame(results).to_json(filepath, orient="records", lines=True)
print("JSON file created successfully for Tg!")

results = []

df_ffv = df.dropna(subset=['FFV'])

for index, data in tqdm(df_ffv[['id', 'SMILES', 'FFV']].iterrows()):
    result = {}
    result['id'] = data.id
    result['SMILES'] = data.SMILES
    result['FFV'] = data.FFV

    batch = tokenizer(data.SMILES, return_tensors="pt")

    batch['decode_input_ids'] = batch['input_ids']

    with torch.no_grad(): # Disable gradient calculation for inference
        outputs = model(
            decoder_input_ids=batch['input_ids'].to(device), 
            attention_mask=batch['attention_mask'].to(device),
            input_ids=batch['decode_input_ids'].to(device),
            output_hidden_states=True
        )

        result['features'] = outputs.encoder_last_hidden_state[0].cpu().numpy()
    results.append(result)

# results
# Save results
filepath = os.path.join(data_dir, "FFV.json")
pd.DataFrame(results).to_json(filepath, orient="records", lines=True)
print("JSON file created successfully for FFV!")

results = []

df_Tc = df.dropna(subset=['Tc'])

for index, data in tqdm(df_Tc[['id', 'SMILES', 'Tc']].iterrows()):
    result = {}
    result['id'] = data.id
    result['SMILES'] = data.SMILES
    result['Tc'] = data.Tc

    batch = tokenizer(data.SMILES, return_tensors="pt")

    batch['decode_input_ids'] = batch['input_ids']

    with torch.no_grad(): # Disable gradient calculation for inference
        outputs = model(
            decoder_input_ids=batch['input_ids'].to(device), 
            attention_mask=batch['attention_mask'].to(device),
            input_ids=batch['decode_input_ids'].to(device),
            output_hidden_states=True
        )

        result['features'] = outputs.encoder_last_hidden_state[0].cpu().numpy()
    results.append(result)

# results
# Save results
filepath = os.path.join(data_dir, "Tc.json")
pd.DataFrame(results).to_json(filepath, orient="records", lines=True)
print("JSON file created successfully for Tc!")

results = []

df_Density = df.dropna(subset=['Density'])

for index, data in tqdm(df_Density[['id', 'SMILES', 'Density']].iterrows()):
    result = {}
    result['id'] = data.id
    result['SMILES'] = data.SMILES
    result['Density'] = data.Density

    batch = tokenizer(data.SMILES, return_tensors="pt")

    batch['decode_input_ids'] = batch['input_ids']

    with torch.no_grad(): # Disable gradient calculation for inference
        outputs = model(
            decoder_input_ids=batch['input_ids'].to(device), 
            attention_mask=batch['attention_mask'].to(device),
            input_ids=batch['decode_input_ids'].to(device),
            output_hidden_states=True
        )

        result['features'] = outputs.encoder_last_hidden_state[0].cpu().numpy()
    results.append(result)

# results
# Save results
filepath = os.path.join(data_dir, "Density.json")
pd.DataFrame(results).to_json(filepath, orient="records", lines=True)
print("JSON file created successfully for Density!")

results = []

df_Rg = df.dropna(subset=['Rg'])

for index, data in tqdm(df_Rg[['id', 'SMILES', 'Rg']].iterrows()):
    result = {}
    result['id'] = data.id
    result['SMILES'] = data.SMILES
    result['Rg'] = data.Rg

    batch = tokenizer(data.SMILES, return_tensors="pt")

    batch['decode_input_ids'] = batch['input_ids']

    with torch.no_grad(): # Disable gradient calculation for inference
        outputs = model(
            decoder_input_ids=batch['input_ids'].to(device), 
            attention_mask=batch['attention_mask'].to(device),
            input_ids=batch['decode_input_ids'].to(device),
            output_hidden_states=True
        )

        result['features'] = outputs.encoder_last_hidden_state[0].cpu().numpy()
    results.append(result)

# results
# Save results
filepath = os.path.join(data_dir, "Rg.json")
pd.DataFrame(results).to_json(filepath, orient="records", lines=True)
print("JSON file created successfully for Rg!")


