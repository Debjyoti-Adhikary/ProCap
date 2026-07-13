import pandas as pd
import os

# Load the CSV file into a DataFrame
dataset_name = "msvd"
input_file = f"{dataset_name}_reframe_captions_frames_full_ai_processed_gpt_object_tracked_threshold_01.csv"
df = pd.read_csv(input_file)

# Determine how many rows each split should have
num_splits = 10
chunk_size = len(df) // num_splits

# Create an output directory if desired
output_dir = "split_csvs"
os.makedirs(output_dir, exist_ok=True)

# Split the DataFrame and save each chunk
for i in range(num_splits):
    start_idx = i * chunk_size
    end_idx = None if i == num_splits - 1 else (i + 1) * chunk_size
    df_chunk = df.iloc[start_idx:end_idx]

    output_file = os.path.join(
        output_dir, f"new_{dataset_name}_split_{i+1:02d}.csv"
    )
    df_chunk.to_csv(output_file, index=False)
    print(f"Saved {output_file} with {len(df_chunk)} rows.")