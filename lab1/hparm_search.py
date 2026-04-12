import random, copy, os
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from model import SimpleCNN
from preprocessing import get_dataloaders
from train import run_training_loop
from utils import load_config, get_device, setup_logging, set_seed, save_config, save_hparams, init_components, set_seed

def run_deep_search():
    """OLD VERSION"""
    """
    Executes a systematic hyperparameter grid search for model optimization.
    This function iterates through multiple combinations of learning rates, 
    batch sizes, and optimizers. For each trial, it initializes a new model, 
    performs training, and logs performance metrics (Loss, Accuracy) to 
    TensorBoard for comparative analysis.
    """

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
                config['optimizer'] = opt_name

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



def run_hparam_search(base_config, num_trials=10):
    """NEW VERSION"""
    # Define search space
    learning_rates = [0.1, 0.01, 0.001, 0.0001]
    batch_sizes = [16, 32, 64, 128]
    optimizers = ["Adam", "SGD"]

    device = get_device()

    
    # Setup reproducibility for this trial
    rng = random.Random(base_config.get('seed', 42))

    for i in range(num_trials):
        # This is faster than reading from disk with load_config
        config = copy.deepcopy(base_config)

        # Pick random values
        config['learning_rate'] = random.choice(learning_rates)
        config['batch_size'] = random.choice(batch_sizes)
        config['optimizer'] = random.choice(optimizers)
         # Search for 10 epochs to save time
        config['epochs'] = 10 
        # print(f"{config['learning_rate']} {config['batch_size']} {config['optimizer']}")
            
        # Update paths for this trial
        config['model_name'] = f"SEARCH_Trial_{i+1}_OPT_{config['optimizer']}_LR_{config['learning_rate']}_BS_{config['batch_size']}"
        config['log_dir'] = os.path.join(config['log_dir'], 'search', config['model_name'])

        writer = SummaryWriter(log_dir=config['log_dir'])
        logger = setup_logging(config['log_dir'])
        save_config(config, config['log_dir'])
        
        logger.info(f"Starting Trial {i+1}/{num_trials}: {config['model_name']}")

        train_loader, test_loader = get_dataloaders(config['batch_size'])
        model, optimizer, criterion, param_count = init_components(config, device)
        logger.info(f"Model parameters: {param_count}")

        try:
            best_test_loss, best_acc = run_training_loop(
                config, model, train_loader, test_loader, optimizer, criterion, device, writer, logger
            )
            save_hparams(writer, config, best_test_loss, best_acc, param_count)
        except Exception as e:
            logger.error(f"Trial failed: {e}")
        finally:
            writer.close()
            for handler in logger.handlers[:]:
                handler.close()
                logger.removeHandler(handler)


if __name__ == "__main__":
    run_deep_search()