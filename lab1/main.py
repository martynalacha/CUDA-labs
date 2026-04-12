import argparse
from torch.utils.tensorboard import SummaryWriter
import torchvision.utils as vutils
import os

from utils import str2bool, load_config, save_config, get_device, init_components, save_hparams, print_system_info, print_dataloader_info, log_preview, set_seed, setup_logging
from hparm_search import run_hparam_search
from train import run_training_loop
from preprocessing import get_dataloaders
from arch_search import run_arch_search
# CLI
def parse_args():
    """Defines command-lien arguments to control the experimient without manually editing the config.yaml file"""

    parser =argparse.ArgumentParser(description="Deep Learning Engineering Pipline")

    # Configuration and metadata
    parser.add_argument('--config', type=str, default='config.yaml', help='Path to config file')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducability')
    parser.add_argument('--model_name', type=str, help='Override experiment display name')
    parser.add_argument('--optimizer', type=str, help='Override optimizer')


    # Training Hyperparameters
    parser.add_argument('--lr', type=float, help='Override learning rate')
    parser.add_argument('--epochs', type=int, help='Override number of epochs')
    parser.add_argument('--batch_size', type=int, help='Override batch size')
    parser.add_argument('--model_type', type=str, help='Override model architecture')

    # Hardware performance
    parser.add_argument('--use_amp', type=str2bool, help='Override AMP usage')
    parser.add_argument('--pin_memory', type=str2bool, help='Override pin_memory')
    parser.add_argument('--num_workers', type=int, help='Override num_workers')

    parser.add_argument('--search', type=str2bool, default=False, help='Run random hyperparameter search')
    parser.add_argument('--model', type=str2bool, default=False, help='Run architecture search')

    return parser.parse_args()


def main():

    # Parse CLI arguments
    args = parse_args()

    # Load base cofiguration
    config = load_config(args.config)

    # Dynamic Override
    cli_args=vars(args)
    for key, value in cli_args.items():
        if value is not None and key in config:
            config[key] = value
    
    if args.search:
        print("Starting Hyperparameter Search...")
        run_hparam_search(config, num_trials=10)
    elif args.model:
        print("Starting Architecture Engineering Search...")
        run_arch_search(config)
    else:
        # Reproducibility & logging paths
        set_seed(config.get('seed', 42))
        config['log_dir'] = os.path.join(config['log_dir'], f"{config['model_name']}")

        # Initialize logger and TensorBoard Writer
        writer = SummaryWriter(log_dir=config['log_dir'])
        logger = setup_logging(config['log_dir'])
        save_config(config, config['log_dir'])

        logger.info(f"Starting experiment: {config['model_name']}")
        logger.info(f"Config: {config}")

        #  Data Preparation
        device = get_device()
        train_loader, test_loader = get_dataloaders(
            config['batch_size'],
            num_workers=config.get('num_workers', 0), 
            pin_memory=config.get('pin_memory', False)
        )

        print_dataloader_info(train_loader, test_loader, logger)

        # Component Setup
        model, optimizer, criterion, param_count = init_components(config, device)

        logger.info(f"Model parameters: {param_count:,}")
        # Initial Visual Logging
        log_preview(writer, train_loader)

        # Training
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