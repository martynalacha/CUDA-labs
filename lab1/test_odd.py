import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as transforms
from model import SimpleCNN

def test_custom_image(image_path, model, device):
    # 1. Load and preprocess the image
    transform = transforms.Compose([
        transforms.Grayscale(),
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    img = Image.open(image_path)
    img_tensor = transform(img).unsqueeze(0).to(device)

    # 2. Run inference
    model.eval()
    with torch.no_grad():
        output = model(img_tensor)
        probabilities = F.softmax(output, dim=1)
        conf, pred = torch.max(probabilities, 1)

    return pred.item(), conf.item()

if __name__ == "__main__":
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Initialize the model architecture
    model = SimpleCNN().to(device)
    
    # 2. Load the saved weights (from main.py)
    model.load_state_dict(torch.load("simple_cnn.pth"))
    print("Model loaded successfully.\n")

    # 3. Test your OOD images
    images_to_test = ["zdj/a.png", "zdj/szum.png"]
    
    for img_path in images_to_test:
        try:
            prediction, confidence = test_custom_image(img_path, model, device)
            print(f"File: {img_path}")
            print(f"-> Predicted Class: {prediction}")
            print(f"-> Confidence: {confidence*100:.2f}%\n")
        except FileNotFoundError:
            print(f"Error: Could not find {img_path}")