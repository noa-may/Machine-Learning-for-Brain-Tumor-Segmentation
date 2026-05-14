import torch
import os
import matplotlib.pyplot as plt

from model import FractalUNet  #model file

# -------------------
# Device
# -------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# -------------------
# Load model
# -------------------
model = FractalUNet().to(device)
model.load_state_dict(torch.load("weights/fractal_unet_combined.pth", map_location=device))
model.eval()

# -------------------
# Create output folder
# -------------------
os.makedirs("outputs", exist_ok=True)

# -------------------
# Visualization function
# -------------------
def show_prediction(img, mask, idx, save_path=None):
    img_input = img.unsqueeze(0).to(device)

    with torch.no_grad():
        pred = torch.sigmoid(model(img_input))

    pred_mask = (pred > 0.5).float().cpu().squeeze()

    # show first channel for display
    img_display = img[0].cpu()

    plt.figure(figsize=(12,4))

    plt.subplot(1,3,1)
    plt.imshow(img_display, cmap='gray')
    plt.title("MRI")

    plt.subplot(1,3,2)
    plt.imshow(mask.squeeze(), cmap='gray')
    plt.title("Ground Truth")

    plt.subplot(1,3,3)
    plt.imshow(pred_mask, cmap='gray')
    plt.title("Prediction")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path)

    plt.show()

# -------------------
# Run on sample data
# -------------------
data_dir = "sample_data"

files = sorted(os.listdir(data_dir))

for i, file in enumerate(files):
    print(f"\nRunning on {file}")

    img, mask = torch.load(os.path.join(data_dir, file))

    show_prediction(
        img,
        mask,
        i,
        save_path=f"outputs/output_{i+1}.png"
    )
