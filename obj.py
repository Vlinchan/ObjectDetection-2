import cv2
import numpy as np

# Load YOLO
net = cv2.dnn.readNet("D:/Project/Object Detection/yolov3.weights", "D:/Project/Object Detection/yolov3.cfg")
net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)

layer_names = net.getLayerNames()
output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]

# Load COCO class labels
with open("D:/Project/Object Detection/coco.names", "r") as f:
    classes = [line.strip() for line in f.readlines()]

# Initialize webcam
cap = cv2.VideoCapture(0)
count = 0

# Get screen resolution
screen_width = 1920  # Replace with your screen width
screen_height = 1080  # Replace with your screen height

while True:
    _, frame = cap.read()
    count += 1
    if count % 2 == 0:
        continue
    
    frame_height, frame_width, channels = frame.shape
    
    # Calculate aspect ratio of frame and screen
    frame_aspect_ratio = frame_width / frame_height
    screen_aspect_ratio = screen_width / screen_height
    
    # Maintain aspect ratio by adding black bars (letterboxing)
    if frame_aspect_ratio > screen_aspect_ratio:
        # Fit to width
        new_width = screen_width
        new_height = int(new_width / frame_aspect_ratio)
    else:
        # Fit to height
        new_height = screen_height
        new_width = int(new_height * frame_aspect_ratio)
    
    resized_frame = cv2.resize(frame, (new_width, new_height))
    
    # Create black canvas of screen size
    canvas = np.zeros((screen_height, screen_width, channels), dtype=np.uint8)
    
    # Center the resized frame on the canvas
    y_offset = (screen_height - new_height) // 2
    x_offset = (screen_width - new_width) // 2
    canvas[y_offset:y_offset+new_height, x_offset:x_offset+new_width] = resized_frame
    
    # Detecting objects
    blob = cv2.dnn.blobFromImage(canvas, 0.00392, (320, 320), (0, 0, 0), True, crop=False)
    net.setInput(blob)
    outs = net.forward(output_layers)
    
    # Showing information on the screen
    class_ids = []
    confidences = []
    boxes = []
    for out in outs:
        for detection in out:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            if confidence > 0.5:
                # Object detected
                center_x = int(detection[0] * screen_width)
                center_y = int(detection[1] * screen_height)
                w = int(detection[2] * screen_width)
                h = int(detection[3] * screen_height)
                
                # Rectangle coordinates
                x = int(center_x - w / 2)
                y = int(center_y - h / 2)
                
                boxes.append([x, y, w, h])
                confidences.append(float(confidence))
                class_ids.append(class_id)
    
    indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)
    
    font = cv2.FONT_HERSHEY_PLAIN
    for i in range(len(boxes)):
        if i in indexes:
            x, y, w, h = boxes[i]
            label = str(classes[class_ids[i]])
            color = (0, 255, 0)
            cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 2)
            cv2.putText(canvas, label, (x, y - 10), font, 2, color, 2)
    
    cv2.imshow("Image", canvas)
    
    # Make the window full screen
    cv2.namedWindow("Image", cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty("Image", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    
    key = cv2.waitKey(1)
    if key == 27:  # Esc key to stop
        break

cap.release()
cv2.destroyAllWindows()