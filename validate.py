from ultralytics import YOLO
import os

def main():
    # Load the best model
    # Adjust path if needed, e.g., "runs/detect/coin_training/weights/best.pt"
    # If you don't have a trained model yet, use 'yolo11n.pt' just to see how it works (but accuracy will be ~0)
    model_path = "runs/detect/coin_training/weights/best.pt"
    
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}")
        print("Please train the model first or check the path.")
        return

    print(f"Loading model for validation: {model_path}")
    model = YOLO(model_path)

    # Validate the model on validation set
    print("Starting validation...")
    metrics = model.val(data="dataset/data.yaml", split="val", plots=True)
    
    # Print key metrics
    print("\nValidation Results:")
    print(f"mAP50 (Mean Average Precision @ IoU 0.5): {metrics.box.map50:.4f}")
    print(f"mAP50-95 (Mean Average Precision @ IoU 0.5:0.95): {metrics.box.map:.4f}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")
    
    print("\nValidation complete. Check the 'runs/detect/val' folder for confusion matrices and curve plots.")

if __name__ == '__main__':
    main()
