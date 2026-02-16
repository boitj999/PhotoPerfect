import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from model import UNet
from dataset import LOLDataset

def train():
    # 1. Hardware Setup (Utilizing your CUDA knowledge)
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    
    print(f"Training on: {device}")

    # 2. Hyperparameters
    epochs = 20
    batch_size = 4
    learning_rate = 0.0001

    # 3. Data Preparation
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
    ])

    train_dataset = LOLDataset(root_dir='data/train', transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    # 4. Model, Loss, and Optimizer
    model = UNet().to(device)
    criterion = nn.MSELoss() # Measures how "off" the pixel colors are
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # 5. The Training Loop
    print("Starting Training...")
    for epoch in range(epochs):
        total_loss = 0
        for low_imgs, high_imgs in train_loader:
            low_imgs, high_imgs = low_imgs.to(device), high_imgs.to(device)

            # Forward pass
            outputs = model(low_imgs)
            loss = criterion(outputs, high_imgs)

            # Backward pass (The math part where weights adjust)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.4f}")

    # 6. Save the "Brain"
    torch.save(model.state_dict(), "photo_perfect_weights.pth")
    print("Training complete! Weights saved to photo_perfect_weights.pth")

if __name__ == "__main__":
    train()