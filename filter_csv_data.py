import pandas as pd
import numpy as np
import os

def main():
    input_filename = "output_with_final_caption_02_merged_dataset_iterative.csv"
    output_filename = "output_with_final_caption_02_merged_dataset_iterative_filtered.csv"

    # Check if the file exists in the current directory.
    # If not, check the 'output_split_csvs' directory based on the project structure.
    if not os.path.exists(input_filename):
        potential_path = os.path.join("output_split_csvs", input_filename)
        if os.path.exists(potential_path):
            input_filename = potential_path
            # If input is in the subdirectory, save output there as well
            output_filename = os.path.join("output_split_csvs", output_filename)
    
    if not os.path.exists(input_filename):
        print(f"Error: Could not find file '{input_filename}'")
        return

    print(f"Loading data from {input_filename}...")
    try:
        df = pd.read_csv(input_filename)
    except Exception as e:
        print(f"Failed to read CSV: {e}")
        return

    original_count = len(df)
    
    # Replace empty strings or strings with only whitespace with NaN
    # This ensures cells that look empty but are not technically NaN are also caught
    df.replace(r'^\s*$', np.nan, regex=True, inplace=True)
    
    # Drop rows with any NaN values
    df_cleaned = df.dropna()
    
    cleaned_count = len(df_cleaned)
    removed_count = original_count - cleaned_count
    
    print(f"Original rows: {original_count}")
    print(f"Rows removed: {removed_count}")
    print(f"Remaining rows: {cleaned_count}")
    
    df_cleaned.to_csv(output_filename, index=False)
    print(f"Filtered data saved to {output_filename}")

if __name__ == "__main__":
    main()
