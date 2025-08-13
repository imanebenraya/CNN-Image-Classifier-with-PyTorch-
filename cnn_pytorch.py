import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms

# -----------------------------
# 1. Define the CNN architecture
# -----------------------------
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        
        # First convolutional layer: 1 input channel → 32 filters
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1)
        
        # Second convolutional layer: 32 input channels → 64 filters
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        
        # Max pooling layer
        self.pool = nn.MaxPool2d(2, 2)
        
        # Fully connected layers
        self.fc1 = nn.Linear(64 * 7 * 7, 128)  
        self.fc2 = nn.Linear(128, 10)  # 10 output classes for digits 0-9
    
    def forward(self, x):
        # Conv1 → ReLU → Pool
        x = self.pool(F.relu(self.conv1(x)))
        
        # Conv2 → ReLU → Pool
        x = self.pool(F.relu(self.conv2(x)))
        
        # Flatten feature maps
        x = x.view(-1, 64 * 7 * 7)
        
        # FC1 → ReLU
        x = F.relu(self.fc1(x))
        
        # Output layer (logits)
        x = self.fc2(x)
        return x

# -----------------------------
# 2. Load MNIST dataset
# -----------------------------
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])
train_data = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
train_loader = torch.utils.data.DataLoader(train_data, batch_size=64, shuffle=True)

# -----------------------------
# 3. Initialize model, loss function, and optimizer
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SimpleCNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# -----------------------------
# 4. Train the network
# -----------------------------
epochs = 3
for epoch in range(epochs):
    running_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        
        # Zero the gradients
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(images)
        
        # Compute loss
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        
        # Update weights
        optimizer.step()
        
        running_loss += loss.item()
    
    print(f"Epoch {epoch+1}/{epochs}, Loss: {running_loss/len(train_loader):.4f}")

print("Training completed successfully!")

# -----------------------------
# 5. Save the model
# -----------------------------
# Save only model weights (recommended for future use)
torch.save(model.state_dict(), "model_state.pth")

# Save the full model (architecture + weights)
torch.save(model, "model_full.pth")

print("Model weights saved to model_state.pth")
print("Full model saved to model_full.pth")