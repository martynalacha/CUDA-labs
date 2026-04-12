import torch
import torchvision.utils as vutils
import os
import time
from torch.cuda.amp import autocast, GradScaler

def train_one_epoch(model, loader, optimizer, criterion, device, scaler=None):

    model.train() # Set the model to training mode
    running_loss = 0.0

    use_amp = scaler is not None
    
    for batch_idx, (data, target) in enumerate(loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()

        with autocast(enabled=use_amp):
            output = model(data)
            loss = criterion(output, target)
        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        running_loss += loss.item()
        
    avg_loss = running_loss / len(loader)
    return avg_loss

def evaluate(model, test_loader, device, criterion):
    model.eval()
    correct = 0
    total = 0
    running_loss = 0.0

    # Disables gradient tracking to save memory and speed up computation
    with torch.no_grad(): 
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            _, predicted = torch.max(output, 1)

            # Calculate loss during evaluation too
            loss = criterion(output, target)
            running_loss += loss.item()
            
            total += target.size(0)
            correct += (predicted == target).sum().item()

    accuracy = 100 * correct / total
    avg_loss = running_loss / len(test_loader)
    return accuracy, avg_loss

def run_training_loop(config, model, train_loader, test_loader, optimizer, criterion, device, writer, logger):
    best_acc = 0.0
    best_test_loss = 0.0
    total_start = time.time()

    use_amp = config.get('use_amp', False)
    scaler = GradScaler() if use_amp else None

    # Reset peak memory stats at the very beginning
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    
    for epoch in range(config['epochs']):

        epoch_start = time.time()

        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device, scaler=scaler)
        test_acc, test_loss = evaluate(model, test_loader, device, criterion)
        epoch_duration = time.time() - epoch_start

        for name, param in model.named_parameters():
            writer.add_histogram(f"Weights/{name}", param, epoch)

        # Measure peak GPU memory used so far (converted to MB)
        if torch.cuda.is_available():
            peak_mem = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        else:
            peak_mem = 0.0
        
        # Log to both TensorBoard and log file
        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Accuracy/test", test_acc, epoch)
        writer.add_scalar("Loss/test", test_loss, epoch)
        writer.add_scalar("Perf/Epoch_Time", epoch_duration, epoch)
        writer.add_scalar("Perf/GPU_Memory_MB", peak_mem, epoch)

        logger.info(
            f"Epoch {epoch+1}/{config['epochs']} | "
            f"Loss: {train_loss:.4f} | Acc: {test_acc:.2f}% | "
            f"Time: {epoch_duration:.2f}s | GPU Mem: {peak_mem:.2f}MB"
        )

        # Save Checkpoint if accuracy improved
        if test_acc > best_acc:
            best_acc = test_acc
            best_test_loss = test_loss
            checkpoint_path = os.path.join(config['log_dir'], "best_model.pth")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'accuracy': best_acc,
            }, checkpoint_path)
            logger.info(f"Saved new best model with accuracy: {best_acc:.2f}%")

    total_duration = time.time() - total_start
    logger.info(f"Total training time: {total_duration:.2f}s")
    writer.add_scalar("Pref/Total_Time", total_duration)

    return best_test_loss, best_acc