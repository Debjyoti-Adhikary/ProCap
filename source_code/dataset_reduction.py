import pandas as pd

def merge_captions_by_video_id(input_csv, output_csv):
    """
    Merge all caption values for the same video_id while keeping other columns constant.

    Args:
        input_csv (str): Path to input CSV file.
        output_csv (str): Path to save the processed CSV file.
    """
    # Load the CSV
    df = pd.read_csv(input_csv)

    # Group by video_id and aggregate
    merged_df = (
        df.groupby('video_id', as_index=False)
          .agg({
              'caption': lambda x: ' | '.join(sorted(set(x))),  # merge unique captions
              'mplug_caption': 'first',
              'video_path': 'first',
              'REFRAME REDUCED TOKENS': 'first',
              'KEY_FRAME_PATHS': 'first',
              'short_caption': 'first',
              'long_caption': 'first',
              'significant_objects': 'first',
              'metadata': 'first'
          })
    )

    # Save the result
    merged_df.to_csv(output_csv, index=False)
    print(f"Processed file saved as: {output_csv}")
    return merged_df


# Example usage
if __name__ == "__main__":
    input_csv = "./output_split_csvs/prominence_output_msvd_split_04.csv" #"./split_csvs/new_msvd_split_01.csv"
    output_csv = "./output_split_csvs/prominence_output_msvd_split_04_merged_dataset.csv"

    merged_data = merge_captions_by_video_id(input_csv, output_csv)
    print(merged_data.head())
    print(merged_data.shape)