import pandas as pd
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.meteor.meteor import Meteor
import nltk
from tqdm import tqdm
nltk.download('wordnet')
nltk.download('omw-1.4')

cc = SmoothingFunction()
# Load the CSV file
df = pd.read_csv('msrvtt_reframe_captions_frames_full_ai_processed_object_tracked_threshold_03.csv')

# Group by video_id and aggregate as needed
result = df.groupby('video_id').agg({
    'caption': list,
    'mplug_caption': 'first',
    'short_caption': 'first',
    'long_caption': 'first'
}).reset_index()

# Initialize scorers
cider_scorer = Cider()
meteor_scorer = Meteor()

def compute_scores(references, candidate):
    # BLEU-4
    refs = [[ref.split() for ref in references]]
    cand = candidate.split()
    bleu = corpus_bleu(refs, [cand], smoothing_function=cc.method4)

    # CIDER
    cider_scorer = Cider()
    cider_refs = {'0': references}
    cider_cand = {'0': [candidate]}
    cider_score, _ = cider_scorer.compute_score(cider_refs, cider_cand)

    # METEOR
    meteor_scorer = Meteor()
    meteor_refs = {'0': references}
    meteor_cand = {'0': [candidate]}
    meteor_score, _ = meteor_scorer.compute_score(meteor_refs, meteor_cand)

    return bleu, cider_score, meteor_score

# Create results dataframe
scores_df = pd.DataFrame(columns=[
    'video_id', 'bleu_mplug', 'cider_mplug', 'meteor_mplug',
    'bleu_short', 'cider_short', 'meteor_short',
    'bleu_long', 'cider_long', 'meteor_long'
])

# Store all scores for averaging
all_scores = []
print("Processing video captions and computing metrics...")
for _, row in tqdm(result.iterrows(), total=result.shape[0]):
    video_scores = {'video_id': row['video_id']}
    captions = [str(c) for c in row['caption']]
    # Compute scores for each candidate type
    for col in ['mplug_caption', 'short_caption', 'long_caption']:
        candidate = str(row[col])    #str(row[col][0] if isinstance(row[col], list) else row[col])
        # print(captions, candidate)
        bleu, cider, meteor = compute_scores(captions, candidate)
        prefix = col.split('_')[0]
        video_scores.update({
            f'bleu_{prefix}': bleu,
            f'cider_{prefix}': cider,
            f'meteor_{prefix}': meteor
        })
    
    all_scores.append(video_scores)

# Create final dataframe
scores_df = pd.DataFrame(all_scores)

# Save individual scores
scores_df.to_csv('video_metric_scores.csv', index=False)

# Calculate average scores
avg_scores = pd.DataFrame([{
    'metric': 'BLEU-4',
    'mplug': scores_df['bleu_mplug'].mean(),
    'short': scores_df['bleu_short'].mean(),
    'long': scores_df['bleu_long'].mean()
}, {
    'metric': 'CIDER',
    'mplug': scores_df['cider_mplug'].mean(),
    'short': scores_df['cider_short'].mean(),
    'long': scores_df['cider_long'].mean()
}, {
    'metric': 'METEOR',
    'mplug': scores_df['meteor_mplug'].mean(),
    'short': scores_df['meteor_short'].mean(),
    'long': scores_df['meteor_long'].mean()
}])

# Save average scores
avg_scores.to_csv('average_metrics.csv', index=False)

print("Individual scores saved to video_metric_scores.csv")
print("Average scores saved to average_metrics.csv")
print("\nAverage Scores:")
print(avg_scores)