# MDCL
Metric–Discriminative Contrastive Learning for Enzyme–Substrate Interaction Prediction

# 1. Clone repository
```bash
git clone https://github.com/liyangyangjy/MDCL.git
cd MDCL/Codes
```

# 2. Install dependencies 
```bash
conda env create -f MDCL.yml
```

# 4. Prepare data
```bash
python grouped_for_TripletLoss.py
```
#Generate the CSV files named ESP_for_TripleLoss_by_enzymetrain_df-experimental-evidence-based_dataset.csv and ESP_for_TripleLoss_by_enzymetrain_df-phylogenetic-evidence-based_dataset.csv
```bash
python generate_embeddings_for_TripletLoss.py --filename ../Data/ESP_for_TripleLoss_by_enzymetrain_df-experimental-evidence-based_dataset.csv
python generate_embeddings_for_TripletLoss.py --filename ../Data/ESP_for_TripleLoss_by_enzymetrain_df-phylogenetic-evidence-based_dataset.csv
```
```bash
python generate_embeddings.py --filename ../Data/ESP_test_df-experimental-evidence-based_dataset.csv
python generate_embeddings.py --filename ../Data/ESP_val_df-phylogenetic-evidence-based_dataset.csv
python generate_embeddings.py --filename ../Data/ESP_test_df-experimental-evidence-based_dataset.csv
python generate_embeddings.py --filename ../Data/ESP_val_df-phylogenetic-evidence-based_dataset.csv
```
# 5. Train
```bash
python train_TripletLoss.py \
  --train_anchor ../Data/ESP_for_TripleLoss_by_enzymetrain_df-phylogenetic-evidence-based_dataset_anchor_enzy.pt \
  --train_positive ../Data/ESP_for_TripleLoss_by_enzymetrain_df-phylogenetic-evidence-based_dataset_positive_smiles.pt \
  --train_negative ../Data/ESP_for_TripleLoss_by_enzymetrain_df-phylogenetic-evidence-based_dataset_negative_smiles.pt \
  --val_enzy ../Data/ESP_val_df-phylogenetic-evidence-based_dataset_enzy.pt \
  --val_smiles ../Data/ESP_val_df-phylogenetic-evidence-based_dataset_smiles.pt \
  --val_y ../Data/ESP_val_df-phylogenetic-evidence-based_dataset_label.pt \
  --test_enzy ../Data/ESP_test_df-phylogenetic-evidence-based_dataset_enzy.pt \
  --test_smiles ../Data/ESP_test_df-phylogenetic-evidence-based_dataset_smiles.pt \
  --test_y ../Data/ESP_test_df-phylogenetic-evidence-based_dataset_label.pt
```
# 6. Finetune
```bash
python finetune_from_best_save.py \
  --train_anchor ../Data/ESP_for_TripleLoss_by_enzymetrain_df-experimental-evidence-based_dataset_anchor_enzy.pt \
  --train_positive ../Data/ESP_for_TripleLoss_by_enzymetrain_df-experimental-evidence-based_dataset_positive_smiles.pt \
  --train_negative ../Data/ESP_for_TripleLoss_by_enzymetrain_df-experimental-evidence-based_dataset_negative_smiles.pt \
  --val_enzy ../Data/ESP_val_df-experimental-evidence-based_dataset_enzy.pt \
  --val_smiles ../Data/ESP_val_df-experimental-evidence-based_dataset_smiles.pt \
  --val_y ../Data/ESP_val_df-experimental-evidence-based_dataset_label.pt \
  --test_enzy ../Data/ESP_test_df-experimental-evidence-based_dataset_enzy.pt \
  --test_smiles ../Data/ESP_test_df-experimental-evidence-based_dataset_smiles.pt \
  --test_y ../Data/ESP_test_df-experimental-evidence-based_dataset_label.pt
  --ckpt best_model_for_TripletLoss.pt
```
#Run the above code.
