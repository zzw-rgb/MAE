import os

from torchvision import transforms


# Device
use_gpu = True
gpu_name = 0

# Model input
image_size = 32
patch_size = 4

# Dataset paths, using torchvision.datasets.ImageFolder layout.
train_data_path = os.path.join("dataset", "train")
test_data_path = os.path.join("dataset", "test")

# Output paths.
run_path = "runs"
save_path = "weights"

# Fixed best-weight paths. Training overwrites these when a new best appears.
stage1_best_model = os.path.join(save_path, "model_stage1_best.pth")
stage2_best_model = os.path.join(save_path, "model_stage2_best.pth")
stage1_latest_model = os.path.join(save_path, "model_stage1_latest.pth")
stage2_latest_model = os.path.join(save_path, "model_stage2_latest.pth")

# Defaults: stage2/main/test load models from weights by default.
stage1_model = stage1_best_model
stage2_model = stage2_best_model
pre_model = stage2_model


def build_train_transform(size=image_size):
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(size, scale=(0.6, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
            transforms.RandomGrayscale(p=0.2),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.2),
            transforms.ToTensor(),
            transforms.Normalize([0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.2010]),
        ]
    )


def build_test_transform(size=image_size):
    return transforms.Compose(
        [
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize([0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.2010]),
        ]
    )


train_transform = build_train_transform()
test_transform = build_test_transform()
main_transform = test_transform
