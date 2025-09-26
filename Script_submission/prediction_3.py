import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision.models import resnet34
from pathlib import Path
import os
from PIL import Image

# Define transformations
transform = transforms.Compose([
    transforms.Resize((96, 96)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Function to process a folder of images and save predictions
def process_image_folder(model, folder_path, output_path, device):
    model.eval()
    all_preds = []
    image_files = sorted(os.listdir(folder_path))  # Sort to ensure consistent order
    
    for image_file in image_files:
        if image_file.lower().endswith(('.png', '.jpg', '.jpeg')):
            # Load and preprocess the image
            img_path = os.path.join(folder_path, image_file)
            image = Image.open(img_path).convert('RGB')
            image = transform(image).unsqueeze(0).to(device)
            
            # Make prediction
            with torch.no_grad():
                output = model(image)
                _, pred = torch.max(output, 1)
                all_preds.append(pred.item())
    
    # Save predictions to results.txt
    results_path = Path(output_path)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(results_path, 'w') as f:
        for pred in all_preds:
            if pred == 1:
                f.write("positive\n")
            else:
                f.write("negative\n")
    
    return len(all_preds)

# Set up device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Load the model
model = resnet34(pretrained=False)
model.fc = nn.Sequential(
    nn.Dropout(p=0.5),
    nn.Linear(model.fc.in_features, 2)
)  # Binary classification
model = model.to(device)

# Load the saved weights
model_path = '/kaggle/input/p3_bestnew/other/default/1/ResNet34_lr0.001_CrossEntropy.pth'
model.load_state_dict(torch.load(model_path))

# Path to the test images folder
test_images_folder = '/kaggle/input/test-images'  # Update this to match your folder path

# Process the images and save predictions
results_path = 'results.txt'
num_processed = process_image_folder(model, test_images_folder, results_path, device)

print(f"Processed {num_processed} images")
print(f"Predictions saved to {results_path}")