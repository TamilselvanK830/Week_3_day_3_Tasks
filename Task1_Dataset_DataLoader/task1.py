import torch
import pandas as pd
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.datasets import load_breast_cancer
data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df["label"] = data.target
df.to_csv("breast_cancer.csv", index=False)
class CsvDataset(Dataset):
    def __init__(self, file):
        self.data = pd.read_csv(file)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        features = self.data.iloc[index, :-1].values
        label = self.data.iloc[index, -1]

        features = torch.tensor(features, dtype=torch.float32)
        label = torch.tensor(label, dtype=torch.long)
        return features, label
def main():
    dataset = CsvDataset("breast_cancer.csv")
    loader = DataLoader(dataset, batch_size=32, shuffle=True)
    features, labels = next(iter(loader))

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(
        dataset, [train_size, val_size]
    )
    print("Training dataset size:", len(train_dataset))
    print("Validation dataset size:", len(val_dataset))
    loader0 = DataLoader(
        train_dataset, batch_size=32, shuffle=True, num_workers=0
    )
    for x, y in loader0:
        print("num_workers=0:", x.shape)
        break
    loader2 = DataLoader(
        train_dataset, batch_size=32, shuffle=True, num_workers=2
    )
    for x, y in loader2:
        print("num_workers=2:", x.shape)
        break
    batch_count = 0
    for x, y in loader:
        batch_count += 1
    print(
        f"\nDataset size: {len(dataset)} | "
        f"batch features: {features.shape} | "
        f"batches: {batch_count}"
    )
if __name__ == "__main__":
    main()