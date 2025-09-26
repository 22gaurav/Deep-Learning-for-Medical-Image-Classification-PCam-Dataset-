import torch
import torch.nn as nn
import torchvision.transforms as transforms
from pathlib import Path
import os
from PIL import Image

# ========== 1. Define Custom Model Architecture ==========
class CustomPCamModel(nn.Module):
    def __init__(self):
        super(CustomPCamModel, self).__init__()

        # Initial Convolution Block
        self.init_conv = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )

        # Residual Blocks
        self.res_block1 = self._residual_block(64, 64)
        self.res_block2 = self._residual_block(64, 128)
        self.res_block3 = self._residual_block(128, 256)

        # Inception-style Module
        self.inception_1x1 = nn.Conv2d(256, 64, kernel_size=1)
        self.inception_3x3 = nn.Conv2d(256, 64, kernel_size=3, padding=1)
        self.inception_5x5 = nn.Conv2d(256, 64, kernel_size=5, padding=2)

        # Global Average Pooling
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)

        # Fully Connected Layer
        self.fc = nn.Sequential(
            nn.Linear(64 * 3, 128),  # 64*3 channels from Inception
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        # Output Layer (single neuron for binary classification)
        self.output = nn.Linear(128, 1)

    def _residual_block(self, in_channels, out_channels):
        """Helper function to create residual blocks"""
        block = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, groups=in_channels, padding=1),  # Depthwise conv
            nn.Conv2d(in_channels, out_channels, kernel_size=1),  # Pointwise conv
            nn.BatchNorm2d(out_channels),
            nn.ReLU()
        )
        skip = nn.Conv2d(in_channels, out_channels, kernel_size=1)  # Skip connection
        return nn.ModuleList([block, skip])  # Return as ModuleList for proper access

    def forward(self, x):
        x = self.init_conv(x)

        # Residual blocks with skip connections
        res1, skip1 = self.res_block1
        res2, skip2 = self.res_block2
        res3, skip3 = self.res_block3

        x = res1(x) + skip1(x)
        x = res2(x) + skip2(x)
        x = res3(x) + skip3(x)

        # Inception module
        x1 = self.inception_1x1(x)
        x2 = self.inception_3x3(x)
        x3 = self.inception_5x5(x)
        x = torch.cat([x1, x2, x3], dim=1)

        # Global average pooling
        x = self.global_avg_pool(x)
        x = x.view(x.size(0), -1)

        # Fully connected + dropout
        x = self.fc(x)

        # Output (sigmoid for binary classification)
        x = torch.sigmoid(self.output(x))
        return x

# Define transformations
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Resize((96, 96)),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Function to process a folder of images and save predictions
def process_image_folder(model, folder_path, output_path, device):
    model.eval()
    all_preds = []
    
    # Get sorted list of image files to maintain order
    image_files = sorted(os.listdir(folder_path))
    
    for image_file in image_files:
        if image_file.lower().endswith(('.png', '.jpg', '.jpeg')):
            # Load and preprocess the image
            img_path = os.path.join(folder_path, image_file)
            image = Image.open(img_path).convert('RGB')
            image = transform(image).unsqueeze(0).to(device)
            
            # Make prediction
            with torch.no_grad():
                output = model(image)
                pred = (output > 0.5).long().squeeze().item()  # Binary thresholding
                all_preds.append(pred)
    
    # Ensure parent directory exists
    results_path = Path(output_path)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(results_path, 'w') as f:
        for pred in all_preds:
            if pred == 1:
                f.write("positive\n")
            else:
                f.write("negative\n")
    
    return len(all_preds)

# ========== Main Execution ==========
# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Initialize the custom model
model = CustomPCamModel().to(device)

# Load the saved weights
model_path = '/kaggle/input/p2_best/other/default/1/p2_1e4.pth'  # Update with your model path
model.load_state_dict(torch.load(model_path))

# Set path to test images folder
test_images_folder = '/kaggle/input/test-images'  # Update this to match your folder path

# Process images and save predictions
results_path = 'results.txt'
num_processed = process_image_folder(model, test_images_folder, results_path, device)

print(f"Processed {num_processed} images")
print(f"Predictions saved to {results_path}")