import torch
import platform
import yaml
import matplotlib.pyplot as plt
import torchvision.utils as vutils
import os
import logging
import random
import numpy as np

def set_seed(seed=42):
    """Sets seeds for reproducibility across python, numpy and pytorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Enusure deterministic behaviour is CuDNN
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)
    print(f"Random seed set to: {seed}")

def setup_logging(log_dir):
    """Sets up a logger that saves to a file and prints to console."""
    os.makedirs(log_dir, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(log_dir, "experiment.log")),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger()


def load_config(path="config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)
    
def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def print_system_info():
    # Additional info if CUDA
    if torch.cuda.is_available():
        print(f"Number of GPUs available: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
            print(f"  Memory Allocated: {torch.cuda.memory_allocated(i)/1024**2:.2f} MB")
            print(f"  Memory Cached   : {torch.cuda.memory_reserved(i)/1024**2:.2f} MB")
            print(f"Peak: {torch.cuda.max_memory_allocated()/1024**2:.2f} MB")
    else:
        print(f"CPU Info: {platform.processor()}")
        
    # Python and CUDA version
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA version  : {torch.version.cuda}")


def inspect_dataset(dataset):
    img_tensor, label = dataset[0]
    print("\n--- Dataset Inspection ---")
    print("Tensor shape:", img_tensor.shape)
    print("Tensor dtype:", img_tensor.dtype)
    print("Tensor min:", img_tensor.min().item())
    print("Tensor max:", img_tensor.max().item())
    print("--------------------------\n")

def print_dataloader_info(train_loader, test_loader):
    print("\n--- DataLoader Info ---")
    print(f"Train dataset size: {len(train_loader.dataset)}")
    print(f"Test dataset size: {len(test_loader.dataset)}")
    print(f"Batch size: {train_loader.batch_size}")
    print(f"Number of train batches per epoch: {len(train_loader)}")
    print(f"Number of test batches per epoch: {len(test_loader)}")
    print("-----------------------\n")

def visualize_sample(dataset):
    print("\n--- Visualizing Sample ---")
    print("Dataset size:", len(dataset))
    
    img_raw, label = dataset[0]
    
    print("Example label:", label)
    print("Raw image type:", type(img_raw))

    plt.imshow(img_raw.squeeze(), cmap="gray")
    plt.title(f"Raw image - label: {label}")
    plt.axis("off")
    plt.show()
    print("--------------------------\n")

def log_metadata(model, train_loader, optimizer, epoch_loss, epoch, writer):
    # Log sample images
    data_iter = iter(train_loader)
    images, _ = next(data_iter)
    img_grid = vutils.make_grid(images[:8])
    writer.add_image("Sample Inputs", img_grid, 0)

    # Log weight histograms
    for name, param in model.named_parameters():
        writer.add_histogram(f"Weights/{name}", param, epoch)



def visualize_predictions(model, test_loader, device):
    """
    Visualizes the first 8 images of a test batch with their predicted vs true labels.
    Also performs inference on a single image.
    """
    model.eval()

    # Get a batch of data
    data_iter = iter(test_loader)
    images, labels = next(data_iter)
    images, labels = images.to(device), labels.to(device)

    # Forward pass
    with torch.no_grad():
        outputs = model(images)
        _, preds = torch.max(outputs, 1)

    # Display first 8 images
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for i, ax in enumerate(axes.flat):
        # Move image to CPU and remove channel dimension for plotting
        img = images[i].cpu().squeeze()
        ax.imshow(img, cmap='gray')
        ax.set_title(f"Pred: {preds[i].item()} / True: {labels[i].item()}")
        ax.axis('off')
    
    plt.tight_layout()
    plt.show()

    # Inference on a single image
    single_img = images[0].unsqueeze(0)  # Add batch dimension [1, 1, 28, 28]
    with torch.no_grad():
        output_single = model(single_img)
        pred_single = torch.argmax(output_single, dim=1)
    
    print(f"\nSingle image prediction: {pred_single.item()}, True label: {labels[0].item()}")

def log_preview(writer, train_loader):
    """Logs a grid of sample images to TensorBoard."""
    data_iter = iter(train_loader)
    images, _ = next(data_iter)
    img_grid = vutils.make_grid(images[:8])
    writer.add_image("Sample Inputs", img_grid, 0)

