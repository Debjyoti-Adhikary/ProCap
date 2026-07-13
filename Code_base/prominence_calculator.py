# import pandas as pd
# from object_prominence import ObjectProminence  # Assumes the class is saved in object_prominence.py
# from ultralytics import YOLO
# from tqdm import tqdm

# # Load CSV
# input_csv = 'msrvtt_reframe_captions_frames_full_ai_processed_object_tracked_threshold_06.csv'
# df = pd.read_csv(input_csv)

# # Initialize detector and prominence calculator
# detector = YOLO('yolov8n.pt')
# prominence_calculator = ObjectProminence(detector)

# # Define function to process each video and extract metadata
# def extract_metadata(video_path):
#     results = prominence_calculator.process_video(video_path)
#     for obj in results:
#         obj.pop('object_id', None)
#         obj.pop('appearance', None)
#         obj.pop('persistence', None)
#         obj.pop('dynamics', None)
#     return results

# # Apply processing to each row with tqdm
# tqdm.pandas(desc="Processing videos")
# df['metadata'] = df['video_path'].progress_apply(extract_metadata)

# # Save the new dataframe
# output_csv = 'reframe_with_temporal_prominence.csv'
# df.to_csv(output_csv, index=False)

# print(f"Saved enhanced DataFrame with metadata to {output_csv}")

import argparse
import pandas as pd
from object_prominence2 import ObjectProminence  # Assumes the class is saved in object_prominence.py
from ultralytics import YOLO
from tqdm import tqdm

# Parse command-line arguments
parser = argparse.ArgumentParser(description="Process videos to extract object prominence metadata.")
parser.add_argument("input_csv", type=str, help="Path to the input CSV file")
parser.add_argument("--output_csv", type=str, default="reframe_with_temporal_prominence.csv", help="Path to the output CSV file")
args = parser.parse_args()

# Load CSV
df = pd.read_csv(args.input_csv)

# Initialize detector and prominence calculator
detector = YOLO('yolov8n.pt')
detector.to("cuda")
prominence_calculator = ObjectProminence(detector)

# Define function to process each video and extract metadata
def extract_metadata(video_path):
    try:
        results = prominence_calculator.process_video(video_path)
        for obj in results:
            obj.pop('object_id', None)
            obj.pop('appearance', None)
            obj.pop('persistence', None)
            obj.pop('dynamics', None)
        return results
    except Exception as e:
        print(f"Error processing {video_path}: {e}")
        return []

# Apply processing to each row with tqdm
tqdm.pandas(desc="Processing videos")
df['metadata'] = df['video_path'].progress_apply(extract_metadata)

# Save the new dataframe
df.to_csv(args.output_csv, index=False)
print(f"Saved enhanced DataFrame with metadata to {args.output_csv}")

# Example command to run this script:
# python prominence_calculator.py ./split_csvs/msrvtt_split_01.csv --output_csv ./output_split_csvs/prominence_output_msrvtt_split_01.csv
# python prominence_calculator.py ./split_csvs/msrvtt_split_02.csv --output_csv ./output_split_csvs/prominence_output_msrvtt_split_02.csv
# python prominence_calculator.py ./split_csvs/msrvtt_split_03.csv --output_csv ./output_split_csvs/prominence_output_msrvtt_split_03.csv
# python prominence_calculator.py ./split_csvs/msrvtt_split_04.csv --output_csv ./output_split_csvs/prominence_output_msrvtt_split_04.csv
# python prominence_calculator.py ./split_csvs/msrvtt_split_05.csv --output_csv ./output_split_csvs/prominence_output_msrvtt_split_05.csv
# python prominence_calculator.py ./split_csvs/temp_msrvtt_reframe_captions_frames_full_ai_processed_object_tracked_threshold_06.csv --output_csv ./output_split_csvs/temp_prominence_output_msrvtt_split_01.csv

# python prominence_calculator.py ./split_csvs/new_msvd_split_01.csv --output_csv ./output_split_csvs/prominence_output_msvd_split_01.csv