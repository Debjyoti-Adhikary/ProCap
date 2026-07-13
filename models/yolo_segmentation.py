from ultralytics import YOLO
import cv2
import os

def yolov8_instance_segmentation(img_path):
    model = YOLO("yolov8m-seg.pt")  # Load the YOLOv8 model
    results = model(img_path, verbose=False)  # Run inference

    image = cv2.imread(img_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    objects = []
    masks = []
    boxes = []
    all_pred_scores = []
    pred_scores = []
    
    for result in results:
        for box, cls, conf in zip(result.boxes.xyxy, result.boxes.cls, result.boxes.conf):
            objects.append(result.names[int(cls)])
            boxes.append([(box[0].item(), box[1].item()), (box[2].item(), box[3].item())])
            all_pred_scores.append(conf.item())
            pred_scores.append(conf.item())
        masks = result.masks  # Get masks if available
    
    return img_path, objects, masks, boxes, all_pred_scores, pred_scores


def yolov8_instance_segmentation_bbox(img_path,save_img=False, model_path='yolov8s-seg.pt', threshold=0.6, output_dir='output_images'):
    model = YOLO(model_path)  # Load YOLOv8 model
    results = model(img_path,verbose=False)  # Run inference    
    image = cv2.imread(img_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    objects = []
    masks = []
    boxes = []
    all_pred_scores = []
    pred_scores = []
        
    for result in results:
        boxes = result.boxes.xyxy.cpu().numpy()  # Get bounding boxes
        masks = result.masks.cpu().numpy() if result.masks is not None else []  # Get masks
        class_ids = result.boxes.cls.cpu().numpy().astype(int)  # Get class IDs
        objects = [result.names[i] for i in class_ids]  # Get class names
        scores = result.boxes.conf.cpu().numpy()  # Get confidence scores
        pred_scores = scores.tolist()

        for i, box in enumerate(boxes):
            if scores[i] < threshold:
                continue
            
            x1, y1, x2, y2 = map(int, box)
            label = f'Class {class_ids[i]}: {scores[i]:.2f}'
            cv2.rectangle(image, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(image, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.25, (0, 255, 0), 2)
    
    # Extract video number from the file path

    if save_img:
        parts = img_path.split('/')
        video_folder = parts[-2]  # Extracting 'video100' from the given path format
        save_dir = os.path.join(output_dir, video_folder)
        os.makedirs(save_dir, exist_ok=True)
        
        output_path = os.path.join(save_dir, os.path.basename(img_path))
        cv2.imwrite(output_path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))  # Save output image
    return img_path, objects, masks, boxes, all_pred_scores, pred_scores
    # return results