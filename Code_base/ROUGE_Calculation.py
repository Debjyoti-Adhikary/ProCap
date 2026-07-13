import pandas as pd
from collections import defaultdict
import ast
from rouge_score import rouge_scorer
import numpy as np

# Function to prepare data from CSV
def prepare_data_for_rouge(df):
    video_data = defaultdict(lambda: {
        'references': [],
        'mplug': None,
        'short': None
    })
    
    for _, row in df.iterrows():
        vid = row['video_id']
        
        # Process ground truth references
        video_data[vid]['references'].append(str(row['caption']).strip())
        
        # Process baseline model (mplug)
        if video_data[vid]['mplug'] is None:
            video_data[vid]['mplug'] = str(row['mplug_caption']).strip()
        
        # Process short captions with error handling
        if video_data[vid]['short'] is None:
            short_cap = str(row['short_caption']).strip()
            try:
                parsed = ast.literal_eval(short_cap)
                if isinstance(parsed, list) and len(parsed) > 0:
                    video_data[vid]['short'] = ' '.join(map(str, parsed))  # Join list elements
                else:
                    video_data[vid]['short'] = ''
            except:
                video_data[vid]['short'] = ''
    
    return video_data

# Function to compute ROUGE scores without stemming
def compute_rouge_scores(video_data):
    # Initialize scorer without stemming
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=False)
    
    results = {
        'mplug': {'scores': [], 'details': {}},
        'short': {'scores': [], 'details': {}}
    }

    for vid, data in video_data.items():
        # Combine multiple references into one string
        reference_text = ' '.join(data['references'])
        
        # Get hypotheses
        mplug_hypo = data['mplug'] or ''
        short_hypo = data['short'] or ''

        # Compute scores
        mplug_score = scorer.score(reference_text, mplug_hypo)
        results['mplug']['scores'].append(mplug_score)
        results['mplug']['details'][vid] = mplug_score

        short_score = scorer.score(reference_text, short_hypo)
        results['short']['scores'].append(short_score)
        results['short']['details'][vid] = short_score

    # Calculate average scores
    def average_scores(scores):
        return {
            metric: {
                'precision': np.mean([s[metric].precision for s in scores]),
                'recall': np.mean([s[metric].recall for s in scores]),
                'f1': np.mean([s[metric].fmeasure for s in scores])
            }
            for metric in ['rouge1', 'rouge2', 'rougeL']
        }
    
    results['mplug']['average'] = average_scores(results['mplug']['scores'])
    results['short']['average'] = average_scores(results['short']['scores'])
    
    return results

# Function to save results in separate files
def save_rouge_results(results, baseline_file='baseline_rouge.txt', model_file='model_rouge.txt'):
    # Save baseline results
    with open(baseline_file, 'w') as f:
        f.write("Baseline Model ROUGE Scores\n")
        f.write("===========================\n")
        for vid, scores in results['mplug']['details'].items():
            f.write(f"\nVideo {vid}:\n")
            for metric, vals in scores.items():
                f.write(f"{metric}: P={vals.precision:.4f} R={vals.recall:.4f} F1={vals.fmeasure:.4f}\n")
        
        f.write("\nAverage Scores:\n")
        for metric, vals in results['mplug']['average'].items():
            f.write(f"{metric}: P={vals['precision']:.4f} R={vals['recall']:.4f} F1={vals['f1']:.4f}\n")

    # Save our model's results
    with open(model_file, 'w') as f:
        f.write("Our Model ROUGE Scores\n")
        f.write("======================\n")
        for vid, scores in results['short']['details'].items():
            f.write(f"\nVideo {vid}:\n")
            for metric, vals in scores.items():
                f.write(f"{metric}: P={vals.precision:.4f} R={vals.recall:.4f} F1={vals.fmeasure:.4f}\n")
        
        f.write("\nAverage Scores:\n")
        for metric, vals in results['short']['average'].items():
            f.write(f"{metric}: P={vals['precision']:.4f} R={vals['recall']:.4f} F1={vals['f1']:.4f}\n")

# Main execution
if __name__ == '__main__':
    # Load data
    df = pd.read_csv('msrvtt_reframe_captions_frames_full_ai_processed.csv')
    
    # Prepare data
    video_data = prepare_data_for_rouge(df)
    
    # Compute scores
    results = compute_rouge_scores(video_data)
    
    # Save results
    save_rouge_results(results)
    print("ROUGE evaluation completed. Results saved to baseline_rouge.txt and model_rouge.txt")
