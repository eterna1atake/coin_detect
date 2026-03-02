from ultralytics import YOLO
import os
import glob

def main():
    # Load the best model from the training run
    model_path = "models/best.pt"
    
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}")
        print("Please verify the path to your 'best.pt' file.")
        return

    print(f"Loading model from: {model_path}")
    model = YOLO(model_path)

    # Define path to directory containing images to test
    # Using the TEST dataset (unseen data) for final evaluation
    test_images_path = "dataset/test/images"
    
    # Get list of all images in the folder (jpg, png, jpeg)
    image_files = glob.glob(os.path.join(test_images_path, "*.jpg")) + \
                  glob.glob(os.path.join(test_images_path, "*.png")) + \
                  glob.glob(os.path.join(test_images_path, "*.jpeg"))
    
    if not image_files:
        print(f"No images found in {test_images_path}")
        return

    # Run inference on the images
    # conf=0.25 means only show detections with >25% confidence
    # save=True saves the resulting images with bounding boxes drawn
    results = model.predict(source=test_images_path, conf=0.5, save=True, name="coin_prediction", exist_ok=True)

    print(f"Prediction complete. Results saved to runs/detect/coin_prediction")

    # Optional: Display info about first result
    print("\nExample result from first image:")
    for box in results[0].boxes:
        class_id = int(box.cls)
        class_name = model.names[class_id]
        confidence = float(box.conf)
        print(f"- Detected: {class_name} ({confidence:.2f})")

if __name__ == '__main__':
    main()
