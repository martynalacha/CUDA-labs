import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
import os

from model import SimpleCNN 

def predict_external(model, image_path, device):
    if not os.path.exists(image_path):
        return None, None

    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])


    img = Image.open(image_path)
    img_tensor = transform(img).unsqueeze(0).to(device)


    model.eval()
    with torch.no_grad():
        logits = model(img_tensor)
        probs = F.softmax(logits, dim=1)
        confidence, prediction = torch.max(probs, 1)

    return prediction.item(), confidence.item()

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Path to the best model from 
    checkpoint_path = "runs/Data_Augmentation/best_model.pth" 
    
    model = SimpleCNN().to(device)
    
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Successfully loaded trained weights from: {checkpoint_path}")
    except FileNotFoundError:
        print(f"Error: Could not find {checkpoint_path}!")
        return


    test_files = ["zdj/a.png", "zdj/szum.png"]

    print("\n--- Out-of-Distribution (OOD) Results ---")
    for file in test_files:
        p, c = predict_external(model, file, device) 
        if p is not None:
            print(f"File: {file:12} | Predicted Class: {p} | Confidence: {c*100:.2f}%")
        else:
            print(f"File: {file:12} | Status: File not found")

if __name__ == "__main__":
    main()