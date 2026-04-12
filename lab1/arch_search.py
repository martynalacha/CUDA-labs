import os
import copy
import time
from torch.utils.tensorboard import SummaryWriter

from utils import get_device, set_seed, setup_logging, save_config, save_hparams, init_components
from preprocessing import get_dataloaders
from train import run_training_loop

def run_arch_search(base_config):
    """
    Executes a comparison of different neural network architectures.
    Hyperparameters are locked to the best configuration from the HPO search.
    """
    device = get_device()
    
    
    architectures = [
        "simple", 
        "deep", 
        "large_kernel", 
        "modern", 
        "gelu", 
        "leaky_relu"
    ]

    # The best model from search_hparam
    optimal_lr = 0.001
    optimal_bs = 64
    optimal_opt = "SGD"
    epochs = 15

    for arch_name in architectures:
        config = copy.deepcopy(base_config)
        
        
        config['learning_rate'] = optimal_lr
        config['batch_size'] = optimal_bs
        config['optimizer'] = optimal_opt
        config['epochs'] = epochs
        config['model_type'] = arch_name 
        
        set_seed(config.get('seed', 42))
        
        config['model_name'] = arch_name
        config['log_dir'] = os.path.join(base_config.get('log_dir', 'runs'), 'architecture', config['model_name'])

        writer = SummaryWriter(log_dir=config['log_dir'])
        logger = setup_logging(config['log_dir'])
        save_config(config, config['log_dir'])
        
        logger.info(f"--- Starting Architecture Trial: {config['model_name']} ---")

        train_loader, test_loader = get_dataloaders(config['batch_size'])
        
        model, optimizer, criterion, param_count = init_components(config, device)
        
        logger.info(f"Model architecture: {arch_name} | Parameters: {param_count:,}")

        start_time = time.time()
        try:
            best_test_loss, best_acc = run_training_loop(
                config, model, train_loader, test_loader, optimizer, criterion, device, writer, logger
            )
            total_time = time.time() - start_time
            logger.info(f"Finished {arch_name} in {total_time:.2f}s | Best Acc: {best_acc:.2f}%")
            
            # Zapisujemy do TensorBoarda
            save_hparams(writer, config, best_test_loss, best_acc, param_count)
            
        except Exception as e:
            logger.error(f"Trial failed for {arch_name}: {e}")
        finally:
            writer.close()
            for handler in logger.handlers[:]:
                handler.close()
                logger.removeHandler(handler)