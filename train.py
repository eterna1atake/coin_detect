from ultralytics import YOLO
import torch
import os

def main():
    # Check device availability
    if torch.backends.mps.is_available():
        device = 'mps'
        print("Using Apple MPS (Metal Performance Shaders) acceleration")
    elif torch.cuda.is_available():
        device = '0'
        print("Using CUDA GPU acceleration")
    else:
        device = 'cpu'
        print("Using CPU")

    # Ensure dataset path is absolute
    dataset_path = os.path.abspath("dataset/data.yaml")
    if not os.path.exists(dataset_path):
        print(f"Error: Dataset configuration not found at {dataset_path}")
        return
    
    print(f"Training with dataset: {dataset_path}")

    # Load a model
    model = YOLO("yolo11n.pt")  # load a pretrained model (YOLO11 Nano)

    # Train the model
    # data: path to your data.yaml file
    # epochs: number of training epochs
    # imgsz: image size
    # project: name of the project directory to save results to
    # name: name of the specific run
    results = model.train(
        data=dataset_path,
        epochs=50,          # Reduced from 100 to 50 for faster training
        imgsz=416,          # Reduced from 640 to 416 (faster processing)
        batch=16,           # Set batch size (try 32 if memory allows)
        cache=True,         # Cache images in RAM (huge speedup for small datasets)
        patience=10,        # Early stopping if no improvement for 10 epochs
        workers=4,          # Increase dataloader workers
        name="coin_training", # New run name for augmented training
        device=device,
        plots=True,
        
        # Augmentations for lighting/glare
        hsv_h=0.02, # Hue adjustment
        hsv_s=0.8,  # Saturation adjustment (helps with washed out colors)
        hsv_v=0.6,  # Brightness/Value adjustment (Crucial for light changes)
        degrees=15, # Rotation (+/- 15 degrees)
        scale=0.6,  # Image scaling (+/- 60%)
        mosaic=1.0, # Mosaic augmentation (Combine 4 images)
    )

    # Validate the model
    metrics = model.val()
    print(f"mAP50-95: {metrics.box.map}")

    # Export the model
    success = model.export(format="onnx")
    print(f"Model exported to ONNX: {success}")

if __name__ == '__main__':
    main()
