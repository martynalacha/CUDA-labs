import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import os
from utils import set_seed
from model import SimpleCNN
from preprocessing import get_dataloaders
from train import run_training_loop
from utils import load_config, get_device, setup_logging, set_seed

"""
Executes a systematic hyperparameter grid search for model optimization.
This function iterates through multiple combinations of learning rates, 
batch sizes, and optimizers. For each trial, it initializes a new model, 
performs training, and logs performance metrics (Loss, Accuracy) to 
TensorBoard for comparative analysis.
"""

def run_deep_search():
    set_seed(42)
    base_config = load_config()
    device = get_device()

    learning_rates = [0.1, 0.01, 0.001, 0.0001]
    batch_sizes = [16, 32, 64, 128]
    optimizers = ["Adam", "SGD"]

    for lr in learning_rates:
        for bs in batch_sizes:
            for opt_name in optimizers:
                run_name = f"SCNN_LR_{lr}_BS_{bs}_optim_{opt_name}"
                trial_dir = os.path.join("runs/search", run_name)
                os.makedirs(trial_dir, exist_ok=True)

                logger = setup_logging(trial_dir)
                writer = SummaryWriter(log_dir=trial_dir)

                logger.info(f"___Starting Trial: {run_name} ---")

                # Updating config
                config = base_config.copy()
                config['learning_rate'] = lr
                config['batch_size'] = bs
                config['log_dir'] = trial_dir

                train_loader, test_loader = get_dataloaders(config['batch_size'])
                model = SimpleCNN().to(device)

                if opt_name == "Adam":
                    optimizer = optim.Adam(model.parameters(), lr=lr)
                else:
                    optimizer = optim.SGD(model.parameters(), lr=lr)

                criterion = nn.CrossEntropyLoss()


                try:
                    final_loss, best_acc = run_training_loop(config, model, train_loader, test_loader, optimizer, criterion, device, writer, logger)
                    logger.info(f"Trial {run_name} completed. Best acc: {best_acc:.2f}%")
                    

                    hparam_dict = {
                        'lr': lr,
                        'batch_size': bs,
                        'optimizer': opt_name
                    }
                    

                    metric_dict = {
                        'hparam/test_accuracy4': best_acc,
                        'hparam/train_loss': final_loss
                    }
 
                    writer.add_hparams(hparam_dict, metric_dict)

                except Exception as e:
                    logger.error(f"Training failed {e}")
                finally:
                    writer.close()

                for handler in logger.handlers[:]:
                    handler.close()
                    logger.removeHandler(handler)


if __name__ == "__main__":
    run_deep_search()