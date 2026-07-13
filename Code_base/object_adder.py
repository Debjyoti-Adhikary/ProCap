import pandas as pd
import torch
from ultralytics import YOLO
from tqdm import tqdm
import os
import sys
import argparse

# Import the YOLO segmentation function
from models.yolo_segmentation import yolov8_instance_segmentation_bbox

def process_video_frames_with_yolo(input_csv, output_csv):
    """
    Process video frames listed in CSV file using YOLO object detection.
    
    Args:
        input_csv (str): Path to input CSV file
        output_csv (str): Path to save the output CSV file
    """
    # Load CSV data
    print(f"Loading CSV from: {input_csv}")
    df = pd.read_csv(input_csv)
    
    # Set device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Initialize YOLO model
    print("Loading YOLO model...")
    yolo_model = YOLO("yolov8s.pt")
    
    # Get unique video IDs and track progress
    unique_videos = df['video_id'].unique()
    print(f"Total videos to process: {len(unique_videos)}")
    
    # Initialize the pred_cls column
    df['pred_cls'] = ""
    
    # Process each unique video
    for idx, video_id in tqdm(enumerate(unique_videos), total=len(unique_videos)):
        try:
            # Get first row for this video_id (assuming KEY_FRAME_PATHS is the same for all rows with same video_id)
            video_row = df[df['video_id'] == video_id].iloc[0]
            
            # Extract frame paths
            frame_paths = video_row['KEY_FRAME_PATHS'].split(' | ')
            
            # Process each frame and collect detected objects
            frame_objects = []
            
            for frame_path in frame_paths:
                frame_path = frame_path.strip()
                
                # Check if frame exists
                if not os.path.exists(frame_path):
                    print(f"Warning: Frame not found: {frame_path}")
                    frame_objects.append("FRAME_NOT_FOUND")
                    continue
                
                try:
                    # Run YOLO detection using the provided function
                    _, pred_cls, _, _, _, _ = yolov8_instance_segmentation_bbox(
                        frame_path,
                        save_img=False,
                        model_path='yolov8s.pt',
                        threshold=0.6,
                        output_dir='output_images'
                    )
                    
                    # Join detected objects into a string
                    if pred_cls:
                        frame_objects.append(", ".join(pred_cls))
                    else:
                        frame_objects.append("NO_OBJECTS_DETECTED")
                        
                except Exception as e:
                    print(f"Error processing frame {frame_path}: {str(e)}")
                    frame_objects.append("DETECTION_ERROR")
                
                # Clear GPU memory
                torch.cuda.empty_cache()
            
            # Join all frame objects with the pipe separator
            pred_cls_str = " | ".join(frame_objects)
            
            # Update all rows for this video_id
            df.loc[df['video_id'] == video_id, 'pred_cls'] = pred_cls_str
            
        except Exception as e:
            print(f"Error processing video {video_id}: {str(e)}")
            df.loc[df['video_id'] == video_id, 'pred_cls'] = "VIDEO_PROCESSING_ERROR"
        
        # Clear GPU memory after each video
        torch.cuda.empty_cache()
    
    # Save the updated CSV
    df.to_csv(output_csv, index=False)
    print(f"Processed {len(unique_videos)} videos. Results saved to {output_csv}")


if __name__ == "__main__":
    input_csv = "msrvtt_reframe_captions_frames_full.csv"
    output_csv = "msrvtt_reframe_captions_frames_full_yolo.csv"
    process_video_frames_with_yolo(input_csv, output_csv)
