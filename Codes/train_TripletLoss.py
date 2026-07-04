import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import confusion_matrix, roc_auc_score, accuracy_score, matthews_corrcoef

from tqdm import tqdm
import numpy as np
import argparse

from model import Contrastive_learning_layer

# -------------------------- Loss --------------------------
class TripletCosineLoss(nn.Module):
    def __init__(self, margin=0.2):
        super().__init__()
        self.margin = margin

    def forward(self, anchor, positive, negative):
        pos_sim = F.cosine_similarity(anchor, positive)
        neg_sim = F.cosine_similarity(anchor, negative)
        loss = torch.clamp(neg_sim - pos_sim + self.margin, min=0.0)
        return loss.mean()


class MLPClassifier(nn.Module):
    def __init__(self, input_dim=128):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.classifier(x)


# ------------------------- Dataset Loader -----------------------
def get_ds_for_triplet(train_anchor, train_pos, train_neg,
                       val_enzy, val_smiles, val_y,
                       test_enzy, test_smiles, test_y, batch_size):

    train_anchor = torch.load(train_anchor)
    train_pos = torch.load(train_pos)
    train_neg = torch.load(train_neg)

    val_enzy = torch.load(val_enzy)
    val_smiles = torch.load(val_smiles)
    val_y = torch.load(val_y)

    test_enzy = torch.load(test_enzy)
    test_smiles = torch.load(test_smiles)
    test_y = torch.load(test_y)

    train_ds = TensorDataset(train_anchor, train_pos, train_neg)
    val_ds = TensorDataset(val_enzy, val_smiles, val_y)
    test_ds = TensorDataset(test_enzy, test_smiles, test_y)

    return (DataLoader(train_ds, batch_size=batch_size, shuffle=True),
            DataLoader(val_ds, batch_size=batch_size, shuffle=False),
            DataLoader(test_ds, batch_size=batch_size, shuffle=False))


# ------------------------- Evaluation ------------------------
@torch.no_grad()
def evaluate_classifier(classifier, embedding_model, loader, device):

    classifier.eval()
    embedding_model.eval()

    all_true, all_pred, all_prob = [], [], []

    for enzy, smiles, y in loader:
        enzy = enzy.to(device)
        smiles = smiles.to(device)
        y = y.float().unsqueeze(1).to(device)

        emb_enzy = embedding_model.encode_enzy(enzy)
        emb_smiles = embedding_model.encode_smiles(smiles)

        emb_diff = torch.abs(emb_enzy - emb_smiles)
        prob = classifier(emb_diff)
        pred = (prob > 0.5).float()

        all_true.append(y.cpu().numpy())
        all_pred.append(pred.cpu().numpy())
        all_prob.append(prob.cpu().numpy())

    y_true = np.concatenate(all_true).astype(int).ravel()
    y_pred = np.concatenate(all_pred).astype(int).ravel()
    y_prob = np.concatenate(all_prob).ravel()

    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    acc = accuracy_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_prob)
    mcc = matthews_corrcoef(y_true, y_pred)

    print("\nEvaluation Results:")
    print(f"ACC: {acc:.4f}")
    print(f"AUC: {auc:.4f}")
    print(f"MCC: {mcc:.4f}")
    print("Confusion matrix:")
    print(np.array([[tn, fp], [fn, tp]]))

    return acc, auc, mcc, np.array([[tn, fp], [fn, tp]])
@torch.no_grad()
def extract_pair_embeddings(embedding_model, loader, device):
    """
    Extract the |e - s| representation for all enzyme-substrate pairs in the test set.
    Returns:
        feats: (N, 128)
        labels: (N,)
    """
    embedding_model.eval()

    feats = []
    labels = []

    for enzy, smiles, y in loader:
        enzy = enzy.to(device)
        smiles = smiles.to(device)

        emb_e = embedding_model.encode_enzy(enzy)
        emb_s = embedding_model.encode_smiles(smiles)

        diff = torch.abs(emb_e - emb_s)

        feats.append(diff.cpu().numpy())
        labels.append(y.numpy())

    feats = np.concatenate(feats, axis=0)
    labels = np.concatenate(labels, axis=0)

    return feats, labels

import umap
import matplotlib.pyplot as plt

def plot_umap_main_figure(feats, labels, save_path=None):
    """
    Main figure: Embedding space separability (UMAP)
    """
    reducer = umap.UMAP(
        n_neighbors=30,
        min_dist=0.1,
        metric="cosine",
        random_state=42
    )

    emb_2d = reducer.fit_transform(feats)

    plt.figure(figsize=(6, 5))

    scatter = plt.scatter(
        emb_2d[:, 0],
        emb_2d[:, 1],
        c=labels,
        cmap="coolwarm",
        s=10,
        alpha=0.75
    )

    cbar = plt.colorbar(scatter)
    cbar.set_label("Interaction Label (0 = Negative, 1 = Positive)")

    plt.title("UMAP Visualization of Enzyme–Substrate Pair Embeddings", fontsize=12)
    plt.xlabel("UMAP-1")
    plt.ylabel("UMAP-2")
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=300)
        print(f"Figure saved to {save_path}")

    plt.show()


# ------------------------------ Training ----------------------------
def train():

    parser = argparse.ArgumentParser()
    parser.add_argument("--train_anchor", type=str, required=True)
    parser.add_argument("--train_positive", type=str, required=True)
    parser.add_argument("--train_negative", type=str, required=True)
    parser.add_argument("--val_enzy", type=str, required=True)
    parser.add_argument("--val_smiles", type=str, required=True)
    parser.add_argument("--val_y", type=str, required=True)
    parser.add_argument("--test_enzy", type=str, required=True)
    parser.add_argument("--test_smiles", type=str, required=True)
    parser.add_argument("--test_y", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    train_loader, val_loader, test_loader = get_ds_for_triplet(
        args.train_anchor, args.train_positive, args.train_negative,
        args.val_enzy, args.val_smiles, args.val_y,
        args.test_enzy, args.test_smiles, args.test_y,
        args.batch_size
    )

    embedding_model = Contrastive_learning_layer().to(device)
    classifier = MLPClassifier(128).to(device)

    optimizer = torch.optim.Adam(
        list(embedding_model.parameters()) + list(classifier.parameters()),
        lr=args.learning_rate
    )

    triplet_loss_fn = TripletCosineLoss(margin=0.2)
    bce_loss_fn = nn.BCELoss()

    best_acc = 0
    best_epoch = 0
    arr = np.array([[0,0],[0,0]])
    
    for epoch in range(500):

        embedding_model.train()
        classifier.train()
        epoch_loss = 0

        for anchor, pos, neg in tqdm(train_loader, desc=f"Epoch {epoch}"):

            anchor = anchor.to(device)
            pos = pos.to(device)
            neg = neg.to(device)

            # -------- Single-input mode encoding ---------
            emb_anchor = embedding_model.encode_enzy(anchor)
            emb_pos = embedding_model.encode_smiles(pos)
            emb_neg = embedding_model.encode_smiles(neg)


            # Triplet loss
            loss_triplet = triplet_loss_fn(emb_anchor, emb_pos, emb_neg)

            # Classification loss
            prob_pos = classifier(torch.abs(emb_anchor - emb_pos))
            prob_neg = classifier(torch.abs(emb_anchor - emb_neg))

            loss_bce = bce_loss_fn(prob_pos, torch.ones_like(prob_pos)) + \
                       bce_loss_fn(prob_neg, torch.zeros_like(prob_neg))

            loss = loss_triplet + loss_bce

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        # ---------------- Validation ----------------------
        acc_val, auc_val, mcc_val, arr= evaluate_classifier(classifier, embedding_model, val_loader, device)


        print(f"Epoch {epoch} | "f"Loss={epoch_loss:.4f} | "f"Val ACC={acc_val:.4f} | "f"Val AUC={auc_val:.4f} | "f"Val MCC={mcc_val:.4f}")


        if acc_val > best_acc:
            best_acc = acc_val
            best_epoch = epoch
            torch.save({
                "embedding": embedding_model.state_dict(),
                "classifier": classifier.state_dict()
            }, "best_model_for_TripletLoss.pt")

    print(f"\nBest epoch = {best_epoch}, best acc = {best_acc:.4f}")
    
    # ---------------- Test best model ----------------------
    ckpt = torch.load("best_model_train.pt", map_location=device)
    embedding_model.load_state_dict(ckpt["embedding"])
    classifier.load_state_dict(ckpt["classifier"])

    # Run after model is loaded in test phase
    feats, labels = extract_pair_embeddings(
        embedding_model,
        test_loader,
        device
    )

    from sklearn.metrics import silhouette_score

    score = silhouette_score(feats, labels, metric="cosine")
    print("Silhouette score:", score)
    
    
    plot_umap_main_figure(
        feats,
        labels,
        save_path="MDCL_embedding_separability_umap.png"
    )

    acc_val, auc_val, mcc_val, arr = evaluate_classifier(classifier, embedding_model, test_loader, device)
    
    tn = arr[0][0]
    fp = arr[0][1]
    fn = arr[1][0]
    tp = arr[1][1]
    acc = (tp + tn) / (tp + tn + fp + fn)
    specificity = tn / (tn + fp) if (tn + fp) else 0
    sensitivity = tp / (tp + fn) if (tp + fn) else 0
    precision = tp / (tp + fp) if (tp + fp) else 0
    recall = sensitivity
    bacc = (specificity + sensitivity) / 2
    mcc = (tp * tn - fp * fn) / np.sqrt((tp + fp)*(tp + fn)*(tn + fp)*(tn + fn) + 1e-8)
    auc = auc_val
    f1 = 2 * precision * recall / (precision + recall + 1e-8)

    print("Test classifier results:")
    print("ACC= ", acc, "bacc= ", bacc, "precision= ", precision,
          "specificity= ", specificity, "sensitivity= ", sensitivity,
          "recall= ", recall, "MCC= ", mcc, "AUC= ", auc, "f1= ", f1)


if __name__ == '__main__':
    train()
