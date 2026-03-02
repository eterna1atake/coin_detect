import cv2
from ultralytics import YOLO
import math

def main():
    # Load the trained model
    model_path = "models/best.pt"
    print(f"Loading model: {model_path}")
    model = YOLO(model_path)

    # Class names (loading from model directly is safer)
    classNames = model.names

    # Initialize Webcam
    # usage: cv2.VideoCapture(0) for built-in camera, 1 for external camera
    cap = cv2.VideoCapture(1)
    
    # Set webcam resolution (optional, adjust if needed)
    cap.set(3, 1280) # Width
    cap.set(4, 720)  # Height

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("Starting webcam... Press 'q' to quit.")

    while True:
        success, img = cap.read()
        if not success:
            print("Failed to read from webcam.")
            break

        # Run inference on the frame
        # Increased confidence threshold to reduce false positives (e.g., face detection)
        results = model(img, stream=True, conf=0.6) 

        # Process results
        for r in results:
            boxes = r.boxes
            for box in boxes:
                # Bounding box coordinates
                x1, y1, x2, y2 = box.xyxy[0]
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                
                # Filter out boxes that are too large (likely faces or close-up objects)
                # Calculate box area relative to frame size
                box_area = (x2 - x1) * (y2 - y1)
                frame_area = img.shape[0] * img.shape[1]
                if box_area / frame_area > 0.2: # If box is > 20% of screen, ignore it
                    continue

                # Confidence
                conf = math.ceil((box.conf[0] * 100)) / 100
                
                # Class name
                cls = int(box.cls[0])
                currentClass = classNames[cls]

                # Draw bounding box
                # Color map for boxes (BGR format)
                color = (0, 255, 0) # Green by default
                
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)

                # Text validation
                # Calculate text size to draw background box for text
                label = f'{currentClass} {conf}'
                t_size = cv2.getTextSize(label, 0, fontScale=1, thickness=2)[0]
                c2 = x1 + t_size[0], y1 - t_size[1] - 3
                
                # Draw text background
                cv2.rectangle(img, (x1, y1), c2, color, -1, cv2.LINE_AA)  # filled
                
                # Draw text
                cv2.putText(img, label, (x1, y1 - 2), 0, 1, [255, 255, 255], thickness=1, lineType=cv2.LINE_AA)

        # Show the image
        cv2.imshow('Coin Detection Realtime', img)

        # Exit on 'q' key press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Release resources
    cap.release()
    cv2.destroyAllWindows()
    print("Webcam released. Exiting.")

if __name__ == '__main__':
    main()
