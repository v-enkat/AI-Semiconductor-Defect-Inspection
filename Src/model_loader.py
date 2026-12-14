# Import required libraries
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F


# Define the CNN architecture
class SemiconductorCNN(nn.Module):

    def __init__(self, num_classes=6):
        super(SemiconductorCNN, self).__init__()

        # Convolutional layers
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)

        # Pooling layer
        self.pool = nn.MaxPool2d(2, 2)

        # Adaptive pooling
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))

        # Fully connected layers
        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):

        # Feature extraction
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))

        # Classification
        x = self.adaptive_pool(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)

        return x


# Define the reusable U-Net convolution block
class DoubleConv(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()

        # Two convolution layers
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)


# Define the trained lightweight U-Net architecture
class SemiconductorUNet(nn.Module):

    def __init__(self):
        super().__init__()

        # Encoder blocks
        self.encoder1 = DoubleConv(1, 16)
        self.encoder2 = DoubleConv(16, 32)
        self.encoder3 = DoubleConv(32, 64)
        self.encoder4 = DoubleConv(64, 128)

        # Bottleneck
        self.bottleneck = DoubleConv(128, 256)

        # Pooling layer
        self.pool = nn.MaxPool2d(2, 2)

        # Decoder blocks
        self.up4 = nn.ConvTranspose2d(256, 128, 2, 2)
        self.decoder4 = DoubleConv(256, 128)

        self.up3 = nn.ConvTranspose2d(128, 64, 2, 2)
        self.decoder3 = DoubleConv(128, 64)

        self.up2 = nn.ConvTranspose2d(64, 32, 2, 2)
        self.decoder2 = DoubleConv(64, 32)

        self.up1 = nn.ConvTranspose2d(32, 16, 2, 2)
        self.decoder1 = DoubleConv(32, 16)

        # Final segmentation output
        self.output_layer = nn.Conv2d(16, 1, 1)

    def forward(self, x):

        # Encoder path
        enc1 = self.encoder1(x)
        enc2 = self.encoder2(self.pool(enc1))
        enc3 = self.encoder3(self.pool(enc2))
        enc4 = self.encoder4(self.pool(enc3))

        # Bottleneck
        bottleneck = self.bottleneck(self.pool(enc4))

        # Decoder path
        dec4 = self.up4(bottleneck)
        dec4 = self.decoder4(torch.cat([dec4, enc4], dim=1))

        dec3 = self.up3(dec4)
        dec3 = self.decoder3(torch.cat([dec3, enc3], dim=1))

        dec2 = self.up2(dec3)
        dec2 = self.decoder2(torch.cat([dec2, enc2], dim=1))

        dec1 = self.up1(dec2)
        dec1 = self.decoder1(torch.cat([dec1, enc1], dim=1))

        # Return segmentation logits
        return self.output_layer(dec1)


# Get project directory
PROJECT_PATH = Path(__file__).resolve().parents[1]

# Select computing device
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# Load the trained CNN model
def load_cnn_model():

    # Locate CNN checkpoint
    model_path = PROJECT_PATH / "Models" / "original_cnn_model.pth"

    # Initialize CNN
    model = SemiconductorCNN(num_classes=6)

    # Load trained weights
    state_dict = torch.load(
        model_path,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    return model, DEVICE


# Load the trained U-Net model
def load_unet_model():

    # Locate U-Net checkpoint
    model_path = PROJECT_PATH / "Models" / "best_unet_model.pth"

    # Initialize lightweight U-Net
    model = SemiconductorUNet()

    # Load trained weights
    state_dict = torch.load(
        model_path,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    return model, DEVICE