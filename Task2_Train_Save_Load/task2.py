import torch
import torch.nn as nn
import torch.optim as optim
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
        label = torch.tensor(label, dtype=torch.float32)

        return features, label

class MLP(nn.Module):

    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(30, 32)
        self.relu = nn.ReLU()
        self.layer2 = nn.Linear(32, 1)

    def forward(self, x):
        x = self.layer1(x)
        x = self.relu(x)
        x = self.layer2(x)
        return x
def main():
    dataset = CsvDataset("breast_cancer.csv")

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size

    train_dataset, val_dataset = random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(
        train_dataset, batch_size=32, shuffle=True
    )

    val_loader = DataLoader(
        val_dataset, batch_size=32, shuffle=False
    )
    model = MLP()
    loss_function = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    for epoch in range(30):

        model.train()
        total_loss = 0

        for features, labels in train_loader:

            labels = labels.view(-1, 1)

            optimizer.zero_grad()

            outputs = model(features)
            loss = loss_function(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(
            f"Epoch {epoch + 1}/30, "
            f"Loss: {total_loss / len(train_loader):.4f}"
        )

    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for features, labels in val_loader:

            outputs = model(features)
            predictions = (torch.sigmoid(outputs) >= 0.5).float()

            correct += (predictions.view(-1) == labels).sum().item()
            total += labels.size(0)

    accuracy_before = correct / total

    print("\nAccuracy Before Saving:", round(accuracy_before, 4))
    torch.save(model.state_dict(), "model.pt")

    new_model = MLP()
    new_model.load_state_dict(
        torch.load("model.pt", map_location="cpu", weights_only=True)
    )

    new_model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for features, labels in val_loader:

            outputs = new_model(features)
            predictions = (torch.sigmoid(outputs) >= 0.5).float()

            correct += (predictions.view(-1) == labels).sum().item()
            total += labels.size(0)

    accuracy_after = correct / total

    print("Accuracy After Loading:", round(accuracy_after, 4))

    print(
        "Same Accuracy:",
        accuracy_before == accuracy_after
    )
    def predict(features):

        new_model.eval()

        features = torch.tensor(
            features, dtype=torch.float32
        ).view(1, -1)

        with torch.no_grad():
            output = new_model(features)
            probability = torch.sigmoid(output).item()
            label = 1 if probability >= 0.5 else 0

        return label, probability
    sample = dataset[0][0].tolist()

    label, probability = predict(sample)

    print("\nNew Prediction:")
    print("Predicted Label:", label)
    print("Probability:", round(probability, 4))

    print("\nExplanation:")
    print("1. state_dict stores the model's learned weights and biases.")
    print("2. It is recommended because it saves only model parameters.")
    print("3. We create a new model and load the saved weights.")
    print("4. eval() switches the model to evaluation mode.")


if __name__ == "__main__":
    main()
