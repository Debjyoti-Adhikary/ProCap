#TO DO LIST:
#1. one video_id variable, extract all the rows with the matching ids,
#list the ground truth and the sota captions, meta data and frame_captions
#2. get all the frame captions and the labels from the prominence score of the video
#3. pass the prominence score along with the objects to the conglomerate_sentences_v2
import ast  # to safely evaluate stringified dicts/lists
import pandas as pd
from conglomerate import conglomerate_sentences_v2


def extract_prominent_objects(metadata_str, threshold=2):
    """
    Extract objects with prominence greater than a threshold.

    Args:
        metadata_str (str): Metadata string from the CSV (list of dicts).
        threshold (float): Minimum prominence to include.

    Returns:
        list of tuples: [(class_label, prominence), ...] sorted by prominence (descending).
    """
    try:
        metadata_list = ast.literal_eval(metadata_str)  # Convert string to list of dicts
    except Exception as e:
        raise ValueError(f"Invalid metadata format: {e}")

    # Collect (class_label, prominence)
    objects = [
        (obj["class_label"], float(obj["prominence"]))
        for obj in metadata_list
        if obj.get("class_label") and float(obj.get("prominence", 0.0)) > threshold
    ]

    # Sort by prominence (highest first)
    objects_sorted = sorted(objects, key=lambda x: x[1], reverse=True)

    return objects_sorted

def process_video(video_id, dataset_path):
    """
    Process a single video_id to gather captions, metadata, and prominence-based objects.
    
    Args:
        video_id (str): The video ID to filter.
        dataset_path (str): Path to 
        the dataset CSV.
        prominence_scores (dict): A dictionary mapping video_id -> list of (object, score).
                                  Example: {"video123": [("person", 0.9), ("car", 0.7)]}
    
    Returns:
        dict: Processed results including captions, metadata, and conglomerated sentences.
    """
    # Load dataset
    df = pd.read_csv(dataset_path)
    #column names: "video_id,caption,mplug_caption,video_path,REFRAME REDUCED TOKENS,KEY_FRAME_PATHS,short_caption,long_caption,significant_objects,metadata"
    # Filter rows for the given video_id
    video_rows = df[df['video_id'] == video_id]
    if video_rows.empty:
        raise ValueError(f"No rows found for video_id {video_id}")

    # Extract relevant fields
    ground_truth_captions = video_rows['caption'].unique().tolist()
    sota_captions = video_rows['mplug_caption'].unique().tolist()
    metadata = video_rows['metadata'].unique().tolist()
    frame_captions = video_rows['REFRAME REDUCED TOKENS'].tolist()
    metadata = extract_prominent_objects(metadata[0], threshold=100)
    # print("=== METADATA OBJECTS WITH PROMINENCE > 2 ===")
    # print(metadata)
    
    # Get prominence score objects
        # Parse metadata and extract objects with prominence
    objects_with_scores = []
    objects = set(object for object, _ in metadata)
    # for meta in metadata:
    #     try:
    #         # meta_list = ast.literal_eval(meta)  # convert string -> list of dicts
    #         for obj in meta:
    #             label = obj.get("class_label")
    #             prominence = obj.get("prominence", 0.0)
    #             if label:
    #                 objects_with_scores.append((label, prominence))
    #                 objects.add(label)
    #     except Exception as e:
    #         print(f"Warning: Could not parse metadata for video {video_id}. Error: {e}")

    # Sort objects by prominence (descending) and deduplicate labels
    objects_sorted = sorted(metadata, key=lambda x: x[1], reverse=True)
    unique_objects = []
    seen = set()
    for obj, score in objects_sorted:
        if obj not in seen:
            unique_objects.append(obj)
            seen.add(obj)
    # print(frame_captions)
    split_captions = [cap.strip() for fc in frame_captions for cap in fc.split("|")]

    # Get only unique ones
    frame_captions = list(set(split_captions))

    # print(frame_captions)
    # Prepare input text for conglomeration
    input_text = (
        f"Ground truth captions: {ground_truth_captions}\n"
        f"SOTA captions: {sota_captions}\n"
        f"Metadata: {metadata}\n"
        f"Frame captions: {frame_captions}\n"
    )

    # Call conglomerate function
    input_text = "Combine the following captions from frames of a video, into a single sentence of 5-8 words to caption the video remove the ones not matching the context of others: '{frame captions}'. Only give the caption without any other text."
    # joined_captions = ', '.join(frame_captions)
    # sentences = short_prompt.replace('{frame captions}', joined_captions)
    # print(objects)
    # return
    conglomerated = conglomerate_sentences_v2(
        sentences=frame_captions,
        objects=set(objects),
        num_responses=3,
        input_text=input_text
    )
    # conglomerated = 'something'

    return {
        "video_id": video_id,
        "ground_truth": ground_truth_captions,
        "sota": sota_captions,
        "metadata": metadata,
        "frame_captions": frame_captions,
        "objects": objects,
        "conglomerated": conglomerated
    }


# Example usage
if __name__ == "__main__":
    dataset_path = "./output_split_csvs/new_prominence_output_msrvtt_split_05.csv"

    # Example prominence scores (replace with actual output from your prominence code)
    # prominence_scores = {
    #     "video123": [("person", 0.9), ("car", 0.7), ("dog", 0.5)]
    # }

    video_id = "video20" #"video737"
    result = process_video(video_id, dataset_path)

    print("=== RESULTS ===")
    # print("Ground Truth Captions:", result["ground_truth"])
    # print("SOTA Captions:", result["sota"])
    # print("Metadata:", result["metadata"])
    print("Frame Captions:", result["frame_captions"])
    print("Objects:", result["objects"])
    print("\nConglomerated Captions:")
    for idx, cap in enumerate(result["conglomerated"], 1):
        print(f"{idx}. {cap}")
