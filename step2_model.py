import torch
import torch.nn as nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# 1. Define the Neural Network Architecture


class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()

        # Convolutional layers act as "filters" sliding over the image to detect shapes
        # in_channels=1 because the images are grayscale (black and white)
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=10, kernel_size=5)
        self.conv2 = nn.Conv2d(in_channels=10, out_channels=20, kernel_size=5)

        # Linear layers make the final decision on which digit (0 through 9) it is
        self.fc1 = nn.Linear(320, 50)
        # The final output must be 10 (for the 10 possible digits)
        self.fc2 = nn.Linear(50, 10)

        self.relu = nn.ReLU()  # Activation function (helps the AI learn complex patterns)
        # Shrinks the image representation to save memory
        self.maxpool = nn.MaxPool2d(kernel_size=2)

    def forward(self, x):
        # This function defines the exact path the image takes through the network
        x = self.maxpool(self.relu(self.conv1(x)))
        x = self.maxpool(self.relu(self.conv2(x)))

        # "Flatten" the 2D image matrices into a 1D vector so the Linear layers can read it
        x = x.view(-1, 320)

        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x


# 2. Instantiate the model and send it to your Dell G15's GPU
model = SimpleCNN().to(device)

print("Neural Network Architecture successfully created!")
print(model)
