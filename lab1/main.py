import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import torchvision.utils as vutils

# Importing our custom modules
from model import SimpleCNN, DeepCNN, LargeKernelCNN, ModernCNN, GeluCNN, LeakyReluCNN
from preprocessing import get_dataloaders
from train import train_one_epoch, evaluate, run_training_loop
from utils import load_config, get_device, print_system_info, print_dataloader_info, log_preview, set_seed, setup_logging

def parse_args():
    parser =argparse.ArgumentParser(description="Deep Learning Engineering Pipline")
    parser.add_argument('--config', type=str, default='config.yaml', help='Path to config file')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducability')
    return parser.parse_args()

def init_components(config, device):
    """Initializes the model, optimizer, and loss function."""

    model_factory = {
        "simple": SimpleCNN,
        "deep": DeepCNN,
        "large_kernel": LargeKernelCNN,
        "modern": ModernCNN,
        "gelu": GeluCNN,
        "leaky_relu": LeakyReluCNN
    }

    model_name = config.get('model_type', 'simple')
    model_class = model_factory.get(model_name, SimpleCNN)
    
    # 3. Inicjalizacja modelu
    model = model_class().to(device)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'])
    criterion = nn.CrossEntropyLoss()
    return model, optimizer, criterion, param_count


def save_hparams(writer, config, final_loss, final_acc, param_count):
    """Logs hyperparameters and final metrics for comparison."""
    hparams = {
        "lr": config['learning_rate'],
        "params": param_count,
        "batch_size": config['batch_size'],
        "optimizer": "Adam",
        "epochs": config['epochs']
    }
    metrics = {
        "hparam/train_loss": final_loss,
        "hparam/test_accuracy": final_acc
    }
    writer.add_hparams(hparams, metrics)

def main():

    args = parse_args()
    set_seed(args.seed)
    
    # 1. Initialization
    config = load_config()
    device = get_device()
    writer = SummaryWriter(log_dir=config['log_dir'])
    logger = setup_logging(config['log_dir'])
    logger.info(f"Starting experiment: {config['model_name']}")
    logger.info(f"Config: {config}")

    # 2. Data Preparation
    train_loader, test_loader = get_dataloaders(config['batch_size'],num_workers=config.get('num_workers', 0), pin_memory=config.get('pin_memory', False))

    # print_system_info()
    print_dataloader_info(train_loader, test_loader)

    # 3. Component Setup
    model, optimizer, criterion, param_count = init_components(config, device)

    logger.info(f"Model parameters: {param_count:,}")
    # 4. Initial Visual Logging
    log_preview(writer, train_loader)

    # 5. Training
    try:
        final_loss, best_acc = run_training_loop(
            config, model, train_loader, test_loader, optimizer, criterion, device, writer, logger
        )
        logger.info(f"Training finished. Best Accuracy: {best_acc:.2f}%")
        save_hparams(writer, config, final_loss, best_acc, param_count)
    except Exception as e:
        logger.error(f"Training failed: {e}")
    finally:
        writer.close()



if __name__ == "__main__":
    main()