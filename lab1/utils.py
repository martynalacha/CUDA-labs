import torch, platform, yaml, os, logging, random, argparse
import matplotlib.pyplot as plt
import torch.nn as nn
import torch.optim as optim
import torchvision.utils as vutils
import numpy as np
from model import SimpleCNN, DeepCNN, LargeKernelCNN, ModernCNN, GeluCNN, LeakyReluCNN
from modelResNet import get_resnet18_strategies

def str2bool(v):
    """Helper function to convert string to boolean for CLI argumetns"""
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    if v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError("Boolean value expected")
    
def save_config(config, log_dir):
    """Saves the final cofiguration dictionary to a YAML file in the log directory."""
    with open(os.path.join(log_dir, "config_resolved.yaml"), "w") as f:
        yaml.dump(config, f)

def set_seed(seed=42):
    """Sets seeds for reproducibility across python, numpy and pytorch."""
    # Standard Python random library
    random.seed(seed)
    # NumPy library for matrix operations
    np.random.seed(seed)
    # PyTorch CPU operations
    torch.manual_seed(seed)
    # PyTorch GPU operations current and all devices
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Force CuDNN to use deterministic algorithms (may slightly reduce speed)
    torch.backends.cudnn.deterministic = True
    # Disable automatic search for the fastest convolution algorithms
    torch.backends.cudnn.benchmark = False
    # Ensure hash-based operations are reproducible
    os.environ['PYTHONHASHSEED'] = str(seed)
    print(f"Random seed set to: {seed}")


def init_components(config, device):
    """Initializes the model, optimizer, and loss function."""

    model_name = config.get('model_type', 'simple')

    if model_name.startswith('resnet_'):
        # Extract mode from string (e.g., 'resnet_frozen' -> 'frozen')
        mode = model_name.replace('resnet_', '')
        model = get_resnet18_strategies(mode=mode).to(device)
    else:
        # Custom CNN models
        model_factory = {
            "simple": SimpleCNN,
            "deep": DeepCNN,
            "large_kernel": LargeKernelCNN,
            "modern": ModernCNN,
            "gelu": GeluCNN,
            "leaky_relu": LeakyReluCNN
        }
        model_class = model_factory.get(model_name, SimpleCNN)
        model = model_class().to(device)
        

    
    # Optimizer and Loss function setup
   
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Optimizer Selection (Factory Pattern)
    opt_name = config.get('optimizer', 'Adam').lower()
    if opt_name == 'SGD':
        optimizer = optim.SGD(model.parameters(), lr=config['learning_rate'], momentum=0.9)
    else:
        optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'])


    criterion = nn.CrossEntropyLoss()
    return model, optimizer, criterion, param_count


def save_hparams(writer, config, final_loss, final_acc, param_count):
    """Logs hyperparameters and final metrics for comparison."""
    hparams = {
        "lr": config['learning_rate'],
        "params": param_count,
        "batch_size": config['batch_size'],
        "optimizer": config['optimizer'],
        "epochs": config['epochs']
    }
    metrics = {
        "hparam/test_loss": final_loss,
        "hparam/test_accuracy": final_acc
    }
    writer.add_hparams(hparams, metrics, run_name=".")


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

def print_dataloader_info(train_loader, test_loader, logger):
    logger.info("\n--- DataLoader Info ---")
    logger.info(f"Train dataset size: {len(train_loader.dataset)}")
    logger.info(f"Test dataset size: {len(test_loader.dataset)}")
    logger.info(f"Batch size: {train_loader.batch_size}")
    logger.info(f"Number of train batches per epoch: {len(train_loader)}")
    logger.info(f"Number of test batches per epoch: {len(test_loader)}")
    logger.info("-----------------------\n")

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

