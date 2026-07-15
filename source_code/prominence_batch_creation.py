#TO DO LIST:
#1. one video_id variable, extract all the rows with the matching ids,
#list the ground truth and the sota captions, meta data and frame_captions
#2. get all the frame captions and the labels from the prominence score of the video
#3. pass the prominence score along with the objects to the conglomerate_sentences_v2
import ast  # to safely evaluate stringified dicts/lists
import pandas as pd
from conglomerate_batch_creation import conglomerate_sentences_v2
import json
import openai
import time
import os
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



def process_video(video_id, dataset_path, save_path=None, prominence_threshold=100.0):
    """
    Reworked to add an `input_text` column for the entire dataset.
    - Aggregates frame captions per video_id (split on "|", stripped, deduped).
    - Extracts prominent objects per video_id using `extract_prominent_objects`.
    - Builds a single prompt string per video_id and assigns it to all rows of that group.

    Args:
        video_id (str): kept for compatibility; used only for optional logging/inspection.
        dataset_path (str): CSV path.
        save_path (str|None): if provided, saves the augmented CSV here.
        prominence_threshold (float): threshold for selecting prominent objects.

    Returns:
        pd.DataFrame: dataframe with new 'input_text' column.
    """
    import pandas as pd

    def _unique_preserve_order(items):
        seen = set()
        out = []
        for x in items:
            if x not in seen:
                seen.add(x)
                out.append(x)
        return out

    # Load dataset
    df = pd.read_csv(dataset_path)
    print("Total rows in dataset:", len(df))

    if "video_id" not in df.columns:
        raise ValueError("Expected a 'video_id' column in the dataset.")

    # Prepare target column
    if "input_text" not in df.columns:
        df["input_text"] = ""

    # Build per-video_id input_text and assign
    for vid, group in df.groupby("video_id", sort=False):
        # 1) Collect and dedupe frame captions
        frame_caps_raw = group["REFRAME REDUCED TOKENS"].dropna().astype(str).tolist()
        split_caps = []
        for fc in frame_caps_raw:
            split_caps.extend([c.strip() for c in fc.split("|") if c.strip()])
        frame_captions = _unique_preserve_order(split_caps)

        # 2) Extract prominent objects from the first usable metadata cell
        metadata_cells = group["metadata"].dropna().astype(str).tolist()
        prominent_pairs = []
        for m in metadata_cells:
            prominent_pairs = extract_prominent_objects(m, threshold=prominence_threshold)
            if prominent_pairs:
                break
        objects_only = _unique_preserve_order([label for label, _ in prominent_pairs])

        # 3) Build the input_text
        sentences = ", ".join(frame_captions) if frame_captions else ""
        short_prompt = "Combine the following sentences from frames of a video, into a single concise sentence to caption the video:'{sentences}'. remove the ones not matching the context of others :\n\n"
        medium_prompt = "Combine the following sentences from frames of a video, into a single concise sentence of 10-12 words to caption the video remove the ones not matching the context of others: '{sentences}'. Only give the caption without any other text."
        long_prompt = "Combine the following sentences from frames of a video, into a single detailed sentence of 15-20 words to caption the video remove the ones not matching the context of others: '{sentences}'. Only give the caption without any other text."
        input_text = short_prompt.replace('{sentences}', sentences)
        # input_text = (
        #     "Combine the following sentences from frames of a video into a single concise sentence "
        #     "to caption the video: " + sentences + ". Remove the ones not matching the context of others."
        # )


        if objects_only:
            input_text += f" Additionally, if relevant, include these objects: {', '.join(objects_only)}."

        # Assign to all rows in this group
        df.loc[group.index, "input_text"] = input_text
    print("Completed building 'input_text' for all video_ids.")
    #print the first 5 rows of input_text column
    print(df["input_text"].head())
    # Optional: save
    if save_path:
        df.to_csv(save_path, index=False)
        print(f"Saved with input_text -> {save_path}")

    # # Optional: quick peek for the requested video_id (if present)
    # try:
    #     if video_id in df["video_id"].values:
    #         sample = df.loc[df["video_id"] == video_id, "input_text"].iloc[0]
    #         print("Sample input_text for", video_id, ":\n", sample[:500]) #, "..."
    # except Exception:
    #     pass

    return df

def build_batch_file_from_df(
    df: pd.DataFrame,
    jsonl_path: str,
    model: str = "gpt-4o-mini",
    input_col: str = "input_text",
    max_output_tokens: int = 64,
):
    """
    Create a JSONL file for the OpenAI Batch API using the Responses endpoint (/v1/responses).
    Each line includes a custom_id to map results back to the dataframe row.

    JSONL line schema:
      {
        "custom_id": "row-<index>",
        "method": "POST",
        "url": "/v1/responses",
        "body": {
          "model": "...",
          "input": "<prompt text>",
          "max_output_tokens": 64
        }
      }
    """
    if input_col not in df.columns:
        raise ValueError(f"Expected column '{input_col}' in dataframe.")

    records = []
    for idx, prompt in df[input_col].fillna("").astype(str).items():
        rec = {
            "custom_id": f"row-{idx}",
            "method": "POST",
            "url": "/v1/responses",
            "body": {
                "model": model,
                "input": prompt,
                "max_output_tokens": max_output_tokens
            },
        }
        records.append(rec)

    with open(jsonl_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    return jsonl_path


def run_batch_and_merge(
    df: pd.DataFrame,
    batch_jsonl_path: str,
    output_col: str = "final_caption",
    poll_interval_sec: int = 15,
    max_wait_seconds: int = 3600,  # e.g., 1 hour; raise or lower as you like
):
    """
    Submits the JSONL file to OpenAI Batch API, waits for completion/finalization,
    then merges outputs into `output_col`. More tolerant of 'finalizing' status.
    """
    import json, time
    from openai import OpenAI

    # Requires the OPENAI_API_KEY environment variable to be set.
    client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    in_file = client.files.create(file=open(batch_jsonl_path, "rb"), purpose="batch")
    batch = client.batches.create(
        input_file_id=in_file.id,
        endpoint="/v1/responses",
        completion_window="24h",
        metadata={"source": "video-captioning-batch"}
    )
    print("Batch created:", batch.id, "status:", batch.status)

    start = time.time()
    status = batch.status

    # Keep polling while in any "active" state, including 'finalizing'
    active_states = {"validating", "queued", "in_progress", "finalizing"}
    while status in active_states:
        if time.time() - start > max_wait_seconds:
            print("Max wait reached; attempting to fetch whatever is available.")
            break
        time.sleep(poll_interval_sec)
        batch = client.batches.retrieve(batch.id)
        status = batch.status
        print("Batch status:", status)

    # Try to pull an output file if present; else inspect error file for diagnostics
    out_file_id = getattr(batch, "output_file_id", None)
    err_file_id = getattr(batch, "error_file_id", None)

    if not out_file_id and status in active_states:
        # one last refresh — sometimes file ids populate a tick later
        time.sleep(2)
        batch = client.batches.retrieve(batch.id)
        out_file_id = getattr(batch, "output_file_id", None)
        err_file_id = getattr(batch, "error_file_id", None)

    if not out_file_id and status not in {"completed", "expired", "canceled", "failed"}:
        print(f"Batch ended (or timed out locally) with status: {status} and no output_file_id yet.")
        if err_file_id:
            try:
                err_stream = client.files.content(err_file_id)
                print("Error file:\n", err_stream.text[:2000])
            except Exception as e:
                print("Could not read error file:", repr(e))
        # You can choose to raise here, or return df unchanged:
        # raise RuntimeError(f"Batch ended with status: {status}")
        return df

    # If we still don't have an output, but we do have an error file, try to surface it
    if not out_file_id and err_file_id:
        try:
            err_stream = client.files.content(err_file_id)
            print("Error file (no output):\n", err_stream.text[:2000])
        except Exception as e:
            print("Could not read error file:", repr(e))
        return df

    if not out_file_id:
        print(f"No output_file_id available. Status: {status}")
        return df

    # Parse results JSONL
    out_stream = client.files.content(out_file_id)
    lines = out_stream.text.strip().splitlines()

    id_to_text = {}
    for line in lines:
        obj = json.loads(line)
        cid = obj.get("custom_id")
        resp = obj.get("response", {})  # /v1/responses shape
        body = resp.get("body") or {}
        text = body.get("output_text")
        if text is None:
            parts = []
            for block in body.get("output", []):
                if block.get("type") == "message":
                    for c in block.get("content", []):
                        if c.get("type") == "output_text":
                            parts.append(c.get("text", ""))
            text = "".join(parts) if parts else ""
        if cid is not None:
            id_to_text[cid] = text

    if output_col not in df.columns:
        df[output_col] = ""

    for idx in df.index:
        cid = f"row-{idx}"
        if cid in id_to_text:
            df.at[idx, output_col] = id_to_text[cid]

    return df

# Example usage
if __name__ == "__main__":
    segment = "01"
    dataset_path = "./output_split_csvs/new_prominence_output_msrvtt_split_"+segment+"_merged_dataset.csv"

    # 1) Build input_text across the whole dataset
    df = process_video(video_id="video5056", dataset_path=dataset_path, save_path=None)

    # 2) Create the batch JSONL from the new input_text column
    jsonl_path = "./jsonl_files/batch_inputs.jsonl"
    build_batch_file_from_df(df, jsonl_path, model="gpt-4o-mini", input_col="input_text", max_output_tokens=64)

    # 3) Submit, wait, and merge outputs into 'final_caption'
    df = run_batch_and_merge(df, jsonl_path, output_col="final_caption", poll_interval_sec=20)

    # 4) Save your augmented dataset
    df.to_csv("./output_split_csvs/output_with_final_caption_"+segment+"_merged_dataset_short_prompt.csv", index=False)



    # video_id = "video5056" #"video737"
    # result = process_video(video_id, dataset_path)

    # print("=== RESULTS ===")
    # print("Ground Truth Captions:", result["ground_truth"])
    # print("SOTA Captions:", result["sota"])
    # print("Metadata:", result["metadata"])
    # print("Frame Captions:", result["frame_captions"])
    # print("Objects:", result["objects"])
    # print("\nConglomerated Captions:")
    # for idx, cap in enumerate(result["conglomerated"], 1):
    #     print(f"{idx}. {cap}")
