# Dataset

The dataset can be downloaded from [Neurips 2025 Open Polymer Dataset](https://www.kaggle.com/competitions/neurips-open-polymer-prediction-2025/data?select=train.csv).

Download the `train.csv` file from the link.

# Install Conda Environment

Create a conda environment and install [Lightning UQ Box](https://lightning-uq-box.readthedocs.io/en/latest/installation.html).

```
pip install lightning-uq-box
```

# Process Dataset

Run the following codes to get the PolyNC and PolyBERT embeddings.

```
python feature.py
python feature_polybert.py
```

# Train UQ models

Run the `train.sh` file. Update it to run the desired UQ model.

```
script="la_.py" # Change this accordingly
```