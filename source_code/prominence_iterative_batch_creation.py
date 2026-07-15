#TO DO LIST:
#1. one video_id variable, extract all the rows with the matching ids,
#list the ground truth and the sota captions, meta data and frame_captions
#2. get all the frame captions and the labels from the prominence score of the video
#3. pass the prominence score along with the objects to the conglomerate_sentences_v2
import ast  # to safely evaluate stringified dicts/lists
from conglomerate_batch_creation import conglomerate_sentences_v2
import csv
import json
import openai
import time
import os
import sys

def extract_prominent_objects(metadata_str, threshold=2):
    """
    Extract objects with prominence greater than a threshold.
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

def _unique_preserve_order(items):
    seen = set()
    out = []
    for x in items:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out

def get_missing_objects(caption, objects_list):
    if not isinstance(caption, str) or not caption:
        return objects_list
    missing = []
    caption_lower = caption.lower()
    for obj in objects_list:
        if obj.lower() not in caption_lower:
            missing.append(obj)
    return missing

def prepare_data_list(dataset_path, prominence_threshold=100.0):
    csv.field_size_limit(sys.maxsize)
    with open(dataset_path, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    print("Total rows in dataset:", len(rows))
    if not rows:
        return []

    if "video_id" not in rows[0]:
        raise ValueError("Expected a 'video_id' column in the dataset.")

    # Group by video_id
    vid_map = {}
    for i, r in enumerate(rows):
        vid = r["video_id"]
        if vid not in vid_map: vid_map[vid] = []
        vid_map[vid].append(i)

    for vid, indices in vid_map.items():
        # 1) Collect frame captions
        frame_caps_raw = [rows[i].get("REFRAME REDUCED TOKENS", "") for i in indices if rows[i].get("REFRAME REDUCED TOKENS")]
        split_caps = []
        for fc in frame_caps_raw:
            split_caps.extend([c.strip() for c in fc.split("|") if c.strip()])
        frame_captions = _unique_preserve_order(split_caps)
        sentences = ", ".join(frame_captions) if frame_captions else ""

        # 2) Extract prominent objects
        for i in indices:
            m = rows[i].get("metadata", "")
            if m:
                prominent_pairs = extract_prominent_objects(m, threshold=prominence_threshold)
                if prominent_pairs:
                    break
        objects_only = _unique_preserve_order([label for label, _ in prominent_pairs])

        for i in indices:
            rows[i]["frame_sentences"] = sentences
            rows[i]["target_objects"] = objects_only
            rows[i]["final_caption"] = rows[i].get("final_caption", "")
            rows[i]["input_text"] = ""
            
    print("Completed preparing data.")
    return rows

def generate_prompts(rows, iteration):
    count = 0
    for row in rows:
        frame_sentences = row.get("frame_sentences", "")
        target_objects = row.get("target_objects", [])
        current_caption = row.get("final_caption", "")
        
        if not frame_sentences:
            row["input_text"] = ""
            continue

        prompt = ""
        if iteration == 0:
            # Initial prompt
            prompt = (
                f"Combine the following sentences from frames of a video, into a single concise sentence "
                f"of 10-12 words to caption the video remove the ones not matching the context of others: "
                f"'{frame_sentences}'. Only give the caption without any other text."
            )
        else:
            # Refinement prompt
            if target_objects:
                missing = get_missing_objects(current_caption, target_objects)
                if missing:
                    missing_str = ", ".join(missing)
                    prompt = (
                        f"The current caption is: '{current_caption}'. "
                        f"The following objects are relevant but missing: {missing_str}. "
                        f"Rewrite the caption to incorporate these objects if they fit the context of the video sentences: '{frame_sentences}'. "
                        f"Keep it concise (10-12 words) and only output the caption."
                    )
        
        row["input_text"] = prompt
        if prompt:
            count += 1
            
    return count

def build_batch_file(rows, jsonl_path, model="gpt-4o-mini", input_col="input_text", max_output_tokens=64):
    records = []
    for idx, row in enumerate(rows):
        prompt = row.get(input_col, "")
        if not prompt.strip():
            continue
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

def run_batch_and_merge(rows, batch_jsonl_path, output_col="final_caption", poll_interval_sec=15, max_wait_seconds=3600):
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
    active_states = {"validating", "queued", "in_progress", "finalizing"}
    while status in active_states:
        if time.time() - start > max_wait_seconds:
            print("Max wait reached.")
            break
        time.sleep(poll_interval_sec)
        batch = client.batches.retrieve(batch.id)
        status = batch.status
        print("Batch status:", status)

    out_file_id = getattr(batch, "output_file_id", None)
    if not out_file_id and status in active_states:
        time.sleep(2)
        batch = client.batches.retrieve(batch.id)
        out_file_id = getattr(batch, "output_file_id", None)

    if not out_file_id:
        print(f"No output_file_id available. Status: {status}")
        return rows

    out_stream = client.files.content(out_file_id)
    lines = out_stream.text.strip().splitlines()
    id_to_text = {}
    for line in lines:
        obj = json.loads(line)
        cid = obj.get("custom_id")
        resp = obj.get("response", {})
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

    for idx, row in enumerate(rows):
        cid = f"row-{idx}"
        if cid in id_to_text:
            row[output_col] = id_to_text[cid]
        elif output_col not in row:
            row[output_col] = ""
    return rows

def save_csv(rows, path):
    if not rows: return
    fieldnames = list(rows[0].keys())
    with open(path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

if __name__ == "__main__":
    segment = "02"
    dataset_path = "./output_split_csvs/new_prominence_output_msrvtt_split_"+segment+"_merged_dataset.csv"
    jsonl_path = "./jsonl_files/batch_inputs_iterative.jsonl"
    save_path = "./output_split_csvs/output_with_final_caption_"+segment+"_merged_dataset_iterative.csv"

    rows = prepare_data_list(dataset_path)

    # Iterative loop: 0 (initial), 1 (refine), 2 (refine)
    for i in range(3):
        print(f"\n=== Starting Iteration {i} ===")
        num_prompts = generate_prompts(rows, iteration=i)
        print(f"Generated {num_prompts} prompts.")
        
        if num_prompts == 0:
            print("No prompts generated. Stopping early.")
            break
            
        build_batch_file(rows, jsonl_path, model="gpt-4o-mini", input_col="input_text")
        iter_col = f"caption_iter_{i}"
        rows = run_batch_and_merge(rows, jsonl_path, output_col=iter_col, poll_interval_sec=20)
        
        for row in rows:
            if row.get(iter_col):
                row["final_caption"] = row[iter_col]
        
        save_csv(rows, save_path)
        print(f"Saved intermediate result to {save_path}")

    print("Processing complete.")