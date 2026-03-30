import cv2
import mediapipe as mp

# --- 1. SET UP THE AI MODEL ---
model_path = 'efficientdet_lite0.tflite'

options = mp.tasks.vision.ObjectDetectorOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
    max_results=50,
    score_threshold=0.3,
    running_mode=mp.tasks.vision.RunningMode.IMAGE
)
detector = mp.tasks.vision.ObjectDetector.create_from_options(options)

# --- 2. LOAD AND PREPARE THE IMAGE ---
image_path = 'test_images/t.png' 
image = cv2.imread(image_path)

if image is None:
    print("Error: Could not read the image.")
else:
    # --- NEW: RESIZE THE IMAGE ---
    # 1. Get the current height and width
    original_height, original_width, _ = image.shape
    
    # 2. Set our new desired width (1000 pixels is a great size for viewing)
    new_width = 1000
    
    # 3. Calculate the new height to keep the image proportions correct
    new_height = int(original_height * (new_width / original_width))
    
    # 4. Actually resize the image!
    image = cv2.resize(image, (new_width, new_height))
    # -----------------------------

    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)

    # --- 3. RUN THE DETECTION ---
    print("Scanning image for objects...")
    detection_result = detector.detect(mp_image)

    student_boxes = []
    phone_boxes = []

    # --- 4. SORT DETECTIONS AND DRAW BASIC BOXES ---
    for detection in detection_result.detections:
        category_name = detection.categories[0].category_name
        bbox = detection.bounding_box
        
        if category_name == 'person':
            student_boxes.append(bbox)
            color = (255, 0, 0) # Blue
        elif category_name == 'cell phone':
            phone_boxes.append(bbox)
            color = (0, 0, 255) # Red
        else:
            continue 
            
        cv2.rectangle(image, (bbox.origin_x, bbox.origin_y), 
                      (bbox.origin_x + bbox.width, bbox.origin_y + bbox.height), color, 2)

    # --- 5. THE DISTRACTION LOGIC (Overlap Check) ---
    distracted_count = 0

    for phone in phone_boxes:
        phone_center_x = phone.origin_x + (phone.width / 2)
        phone_center_y = phone.origin_y + (phone.height / 2)
        
        for student in student_boxes:
            if (student.origin_x < phone_center_x < student.origin_x + student.width) and \
               (student.origin_y < phone_center_y < student.origin_y + student.height):
                
                distracted_count += 1
                
                cv2.rectangle(image, (student.origin_x, student.origin_y), 
                              (student.origin_x + student.width, student.origin_y + student.height), 
                              (0, 165, 255), 4) 
                
                cv2.putText(image, 'DISTRACTED!', (student.origin_x, student.origin_y - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)

    # --- 6. DISPLAY DASHBOARD TEXT ---
    MAX_CAPACITY = 30 
    student_count = len(student_boxes)

    cv2.rectangle(image, (0, 0), (350, 150), (0, 0, 0), -1) 
    
    cv2.putText(image, f'Students: {student_count}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(image, f'Distracted: {distracted_count}', (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
    
    if student_count > MAX_CAPACITY:
        cv2.putText(image, 'ALERT: OVER CAPACITY!', (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2) 
    else:
        cv2.putText(image, 'Status: Safe Capacity', (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2) 

    # --- 7. SHOW THE RESULT ---
    cv2.imshow('Smart Attendance - Full Logic', image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()