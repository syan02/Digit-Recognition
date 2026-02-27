import torch
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

# 1. Check for the Dell G15's NVIDIA GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# 2. Prepare the Data
# Neural networks read numbers, not raw images.
# ToTensor() converts the image pixels into a mathematical matrix (tensor)
transform = transforms.ToTensor()

# 3. Download the MNIST Dataset (70,000 handwritten digits)
print("Downloading dataset...")
train_dataset = datasets.MNIST(
    root='./data', train=True, download=True, transform=transform)

# 4. Grab the very first image and its correct answer (label) from the dataset
image, label = train_dataset[0]  # Gets the first image and its label

# 5. Visualize the image on your screen
# We use.squeeze() to format the matrix properly for matplotlib
plt.imshow(image.squeeze(), cmap='gray')
plt.title(f"Ground Truth Label: {label}")
plt.axis('off')  # Hides the axis numbers
plt.show()

