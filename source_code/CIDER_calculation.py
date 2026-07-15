"""
Computes CIDEr-D scores (mPLUG-2 protocol) between the mPLUG-2 baseline
caption, the short prompt-based variant, and the ground-truth references,
per video_id, from a merged captions CSV.
"""
import pandas as pd
import ast
from pycocoevalcap.ciderD.ciderD import CiderD
from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
from collections import defaultdict

def prepare_mplug_data(df):
    """Prepare data in mPLUG-2 evaluation format"""
    video_data = defaultdict(lambda: {
        'references': [],
        'mplug': None,
        'short': None
    })

    for _, row in df.iterrows():
        vid = row['video_id']

        # Process ground truth (multiple references)
        video_data[vid]['references'].append(str(row['caption']))

        # Process baseline model (mPLUG)
        if video_data[vid]['mplug'] is None:
            video_data[vid]['mplug'] = str(row['mplug_caption']).strip()

        # Process short captions with mPLUG-style parsing
        if video_data[vid]['short'] is None:
            short_cap = str(row['short_caption']).strip()
            try:
                parsed = ast.literal_eval(short_cap)
                if isinstance(parsed, list) and len(parsed) > 0:
                    video_data[vid]['short'] = ' '.join(parsed)  # Join list to string
                else:
                    video_data[vid]['short'] = ''
            except:
                video_data[vid]['short'] = ''

    return video_data

def compute_mplug_cider(video_data):
    """Compute CIDEr-D scores using mPLUG-2's official methodology"""
    cider_scorer = CiderD(df='corpus')
    tokenizer = PTBTokenizer()

    # Prepare references
    refs = {vid: [{'caption': cap} for cap in data['references']]
           for vid, data in video_data.items()}
    refs_tokenized = tokenizer.tokenize(refs)

    # Compute scores for both models
    def score_model(candidate_dict):
        candidates = {vid: [{'caption': cap}] for vid, cap in candidate_dict.items()}
        candidates_tokenized = tokenizer.tokenize(candidates)
        return cider_scorer.compute_score(refs_tokenized, candidates_tokenized)

    mplug_scores = score_model({vid: data['mplug'] for vid, data in video_data.items()})
    short_scores = score_model({vid: data['short'] for vid, data in video_data.items()})

    return {
        'mplug': {'average': mplug_scores[0], 'scores': mplug_scores[1]},
        'short': {'average': short_scores[0], 'scores': short_scores[1]}
    }

def save_mplug_results(results, filename='cider_results_latest.txt'):
    """Save results in mPLUG-2 style format"""
    with open(filename, 'w') as f:
        f.write("CIDEr-D Evaluation Results (mPLUG-2 Protocol)\n")
        f.write("============================================\n\n")

        f.write("Baseline Model (mPLUG):\n")
        f.write(f"Average Score: {results['mplug']['average']:.4f}\n\n")

        f.write("Our Model (Short):\n")
        f.write(f"Average Score: {results['short']['average']:.4f}\n\n")

        f.write("Per-Video Scores:\n")
        f.write("-----------------\n")
        for vid in results['mplug']['scores']:
            f.write(f"Video {vid}:\n")
            f.write(f"  Baseline: {results['mplug']['scores'][vid]:.4f}\n")
            f.write(f"  Our Model: {results['short']['scores'][vid]:.4f}\n\n")

# Usage
if __name__ == "__main__":
    # Install required package
    # !pip install git+https://github.com/salaniz/pycocoevalcap.git

    # Load data
    df = pd.read_csv('msrvtt_reframe_captions_frames_full_ai_processed.csv')

    # Prepare data in mPLUG format
    video_data = prepare_mplug_data(df)

    # Compute scores
    results = compute_mplug_cider(video_data)

    # Save results
    save_mplug_results(results)
    print("CIDEr-D evaluation completed. Results saved to cider_results.txt")
