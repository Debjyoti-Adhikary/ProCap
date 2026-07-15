#!/usr/bin/env python
"""
Video Caption Metrics Evaluation

This script computes evaluation metrics for video captions:
- BLEU
- METEOR
- CIDEr
- ROUGE-L

Usage:
    python video_caption_metrics.py --dataset [CSV_FILE] --output [OUTPUT_FILE]

Requirements:
    - pandas
    - numpy
    - tqdm
    - pycocoevalcap (pip install git+https://github.com/salaniz/pycocoevalcap)
    - Java 1.8.0 (for METEOR metric)
"""

import argparse
import os
import sys
import pandas as pd
import numpy as np
import math
from tqdm import tqdm
import json
from collections import defaultdict

def ensure_string(value):
    """
    Convert any value to a string, safely handling NaN, None, and other non-string types.
    
    Args:
        value: Any value that needs to be converted to string
        
    Returns:
        A string representation of the value
    """
    if value is None:
        return ""
    elif isinstance(value, float) and math.isnan(value):
        return ""
    elif isinstance(value, (int, float)):
        return str(value)
    else:
        return str(value)

def evaluate_captions(dataset_path, output_path):
    """
    Evaluate captions using BLEU, METEOR, CIDEr, and ROUGE-L metrics.
    
    Args:
        dataset_path: Path to the CSV file containing captions
        output_path: Path to save the evaluation results
        
    Returns:
        Dictionary containing evaluation results
    """
    # Ensure required packages are installed
    try:
        from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
        from pycocoevalcap.bleu.bleu import Bleu
        from pycocoevalcap.meteor.meteor import Meteor
        from pycocoevalcap.rouge.rouge import Rouge
        from pycocoevalcap.cider.cider import Cider
    except ImportError as e:
        print(f"Error: Required package is not installed: {e}")
        print("Please install pycocoevalcap using: pip install git+https://github.com/salaniz/pycocoevalcap")
        return None
    
    # Load the dataset
    print(f"Loading dataset from {dataset_path}...")
    try:
        df = pd.read_csv(dataset_path)
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return None
    
    # Check required columns
    required_columns = ['video_id', 'caption', 'mplug_caption', 'short_caption', 'long_caption']
    for col in required_columns:
        if col not in df.columns:
            print(f"Error: Required column '{col}' not found in dataset.")
            return None
    
    # Extract unique video IDs
    unique_videos = df['video_id'].unique()
    print(f"Number of unique videos: {len(unique_videos)}")
    print(f"Total number of captions: {len(df)}")
    
    print("Preparing references and hypotheses...")
    
    # Group captions by video_id
    video_to_captions = defaultdict(list)
    for _, row in df.iterrows():
        video_to_captions[row['video_id']].append(row['caption'])
    
    # Initialize dictionaries
    refs = {}
    mplug_hyps = {}
    short_hyps = {}
    long_hyps = {}
    
    # Populate dictionaries with proper string conversion
    for video_id in tqdm(unique_videos, desc="Processing videos"):
        # References - ensure all captions are strings
        refs[video_id] = [{'caption': ensure_string(caption)} for caption in video_to_captions[video_id]]
        
        # Hypotheses (taking first instance for each video) - ensure all values are strings
        video_data = df[df['video_id'] == video_id]
        mplug_hyps[video_id] = [{'caption': ensure_string(video_data['mplug_caption'].iloc[0])}]
        short_hyps[video_id] = [{'caption': ensure_string(video_data['short_caption'].iloc[0])}]
        long_hyps[video_id] = [{'caption': ensure_string(video_data['long_caption'].iloc[0])}]
    
    print("Tokenizing captions...")
    
    # Initialize tokenizer
    tokenizer = PTBTokenizer()
    
    # Tokenize with correctly formatted data
    try:
        refs_tokenized = tokenizer.tokenize(refs)
        mplug_hyps_tokenized = tokenizer.tokenize(mplug_hyps)
        short_hyps_tokenized = tokenizer.tokenize(short_hyps)
        long_hyps_tokenized = tokenizer.tokenize(long_hyps)
    except Exception as e:
        print(f"Error during tokenization: {e}")
        raise
    
    # Initialize scorers
    scorers = [
        (Bleu(4), ["Bleu_1", "Bleu_2", "Bleu_3", "Bleu_4"]),
        (Meteor(), "METEOR"),
        (Rouge(), "ROUGE_L"),
        (Cider(), "CIDEr")
    ]
    
    # Compute scores
    print("Computing scores...")
    mplug_results = {}
    short_results = {}
    long_results = {}
    
    for scorer, method in scorers:
        print(f"Computing {scorer.method()} score...")
        
        # mplug_caption vs caption
        try:
            score, scores = scorer.compute_score(refs_tokenized, mplug_hyps_tokenized)
        except Exception as e:
            print(f"Error computing {scorer.method()} for mplug_caption: {e}")
            continue
            
        if isinstance(method, list):
            for sc, m in zip(score, method):
                mplug_results[m] = sc
        else:
            mplug_results[method] = score
            
        # short_caption vs caption
        try:
            score, scores = scorer.compute_score(refs_tokenized, short_hyps_tokenized)
        except Exception as e:
            print(f"Error computing {scorer.method()} for short_caption: {e}")
            continue
            
        if isinstance(method, list):
            for sc, m in zip(score, method):
                short_results[m] = sc
        else:
            short_results[method] = score
            
        # long_caption vs caption
        try:
            score, scores = scorer.compute_score(refs_tokenized, long_hyps_tokenized)
        except Exception as e:
            print(f"Error computing {scorer.method()} for long_caption: {e}")
            continue
            
        if isinstance(method, list):
            for sc, m in zip(score, method):
                long_results[m] = sc
        else:
            long_results[method] = score
    
    # Combine all results
    all_results = {
        "mplug_caption": mplug_results,
        "short_caption": short_results,
        "long_caption": long_results
    }
    
    # Write results to file
    if output_path:
        with open(output_path, 'w') as f:
            f.write("Video Caption Evaluation Metrics\n")
            f.write("==============================\n\n")
            f.write(f"Dataset: {dataset_path}\n")
            f.write(f"Number of unique videos: {len(unique_videos)}\n")
            f.write(f"Total number of captions: {len(df)}\n\n")
            
            f.write("mplug_caption vs caption:\n")
            for metric, score in mplug_results.items():
                f.write(f"  {metric}: {score:.4f}\n")
            f.write("\n")
            
            f.write("short_caption vs caption:\n")
            for metric, score in short_results.items():
                f.write(f"  {metric}: {score:.4f}\n")
            f.write("\n")
            
            f.write("long_caption vs caption:\n")
            for metric, score in long_results.items():
                f.write(f"  {metric}: {score:.4f}\n")
        
        print(f"Results saved to {output_path}")
    
    return all_results

def main():
    """Main function to parse arguments and call evaluation"""
    parser = argparse.ArgumentParser(description="Evaluate video captions using standard metrics")
    parser.add_argument("--dataset", required=True, help="Path to the CSV file containing captions")
    parser.add_argument("--output", default="caption_metrics_results.txt", help="Output file to save results")
    args = parser.parse_args()
    
    try:
        results = evaluate_captions(args.dataset, args.output)
        if results is None:
            print("Evaluation failed.")
            sys.exit(1)
    except Exception as e:
        print(f"Error occurred: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()