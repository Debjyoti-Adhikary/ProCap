import pandas as pd
from conglomerate import conglomerate_sentences_v2
SHORT_PROMPT = "Combine the following sentences from frames of a video, into a single sentence of 5-8 words to caption the video remove the ones not matching the context of others :\n\n  Just give the caption without any other text."
LONG_PROMPT = "Combine the following sentences from frames of a video, into a single sentence to caption a video, remove the ones not matching the context of others :\n\n. Just give the caption without any other text."

def process_captions(df):
    """Main processing workflow"""

    mask = df['REFRAME REDUCED TOKENS'].notna() & (df['REFRAME REDUCED TOKENS'].str.strip() != "")
    filtered_df = df[mask].copy()
    # Get unique video paths with their captions
    unique_videos = filtered_df.drop_duplicates('video_path')[['video_path', 'REFRAME REDUCED TOKENS']]
    
    # Convert pipe-separated captions to lists
    unique_videos['captions'] = unique_videos['REFRAME REDUCED TOKENS'].str.split('|').apply(
        lambda x: [cap.strip() for cap in x if cap.strip() and cap!= []]
    )

    print(f"Processing {len(unique_videos)} unique videos with captions...")
    # exit()
    # Process captions for unique videos
    unique_videos['short_caption'] = unique_videos['captions'].apply(
        lambda x: conglomerate_sentences_v2(x,None,1, SHORT_PROMPT)
    )
    
    unique_videos['long_caption'] = unique_videos['captions'].apply(
        lambda x: conglomerate_sentences_v2(x,None,1,LONG_PROMPT)
    )

    # Merge processed captions back to original dataframe
    result_df = df.merge(
        unique_videos[['video_path', 'short_caption', 'long_caption']],
        on='video_path',
        how='left'
    )
    
    return result_df


# Usage example
input_df = pd.read_csv('msvd_reframe_captions_frames_full.csv')  # Change with different dataset if needed
# Ensure the input DataFrame has the required column
processed_df = process_captions(input_df)
print(processed_df.head())  # Display first few rows of processed DataFrame
# Save the processed DataFrame to a new CSV file
processed_df.to_csv('msvd_reframe_captions_frames_full_ai_processed_gpt.csv', index=False) # Change with different dataset if needed

# import os
# import pandas as pd
# from conglomerate import conglomerate_sentences_v3
# SHORT_PROMPT = "Combine the following sentences from frames of a video, into a single sentence of 5-8 words to caption the video remove the ones not matching the context of others :\n\n"
# LONG_PROMPT = "Combine the following sentences from frames of a video, into a single sentence of caption the video remove the ones not matching the context of others :\n\n"


# def process_captions_incremental(input_csv, output_csv):
#     """Main processing workflow with incremental saving"""


#     required_columns = ['video_path', 'short_caption', 'long_caption']
#     # Load existing processed data if available
#     if os.path.exists(output_csv):
#         processed_df = pd.read_csv(output_csv)
#         processed_video_paths = set(processed_df['video_path'])
#     else:
#         processed_df = pd.DataFrame(columns=required_columns)
#         processed_video_paths = set()

#     # Load input data
#     df = pd.read_csv(input_csv)
    
#     # Filter valid entries
#     mask = df['REFRAME REDUCED TOKENS'].notna() & (df['REFRAME REDUCED TOKENS'].str.strip() != "")
#     filtered_df = df[mask].copy()
    
#     # Get unique video paths with captions
#     unique_videos = filtered_df.drop_duplicates('video_path')[['video_path', 'REFRAME REDUCED TOKENS']]
    
#     # Convert captions to lists
#     unique_videos['captions'] = unique_videos['REFRAME REDUCED TOKENS'].str.split('|').apply(
#         lambda x: [cap.strip() for cap in x if cap.strip()]
#     )

#     # Process unprocessed videos
#     for idx, row in unique_videos.iterrows():
#         if row['video_path'] in processed_video_paths:
#             continue
            
#         try:
#             short = conglomerate_sentences_v3(row['captions'], None, 1, SHORT_PROMPT)
#             long = conglomerate_sentences_v3(row['captions'], None, 1, LONG_PROMPT)
            
#             new_row = pd.DataFrame([{
#                 'video_path': row['video_path'],
#                 'short_caption': short,
#                 'long_caption': long
#             }])
            
#             # Append and save incrementally
#             processed_df = pd.concat([processed_df, new_row], ignore_index=True)
#             processed_df.to_csv(output_csv, index=False)
            
#             # Update processed paths
#             processed_video_paths.add(row['video_path'])
            
#         except Exception as e:
#             print(f"Error processing {row['video_path']}: {str(e)}")
#             continue

#     # Merge results with original dataframe
#     final_df = df.merge(
#         processed_df[['video_path', 'short_caption', 'long_caption']],
#         on='video_path',
#         how='left'
#     )
    
#     return final_df


# processed = process_captions_incremental(
#     'msrvtt_reframe_captions_frames_full.csv',
#     'msrvtt_reframe_captions_frames_full_ai_processed_llama_v2.csv'
# )