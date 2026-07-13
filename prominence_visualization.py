import matplotlib.pyplot as plt
import os

# 1. Extracted Data
labels = ['caption', 'mplug_caption', 'short_caption', 'long_caption']

# MSRVTT Dataset
msrvtt_completeness = [0.7841, 0.8654, 0.8491, 0.8485]
msrvtt_inconsistency = [0.2159, 0.1346, 0.1509, 0.1515]

# MSVD Dataset
msvd_completeness = [0.7647, 0.8619, 0.8656, 0.8508]
msvd_inconsistency = [0.2353, 0.1382, 0.1344, 0.1492]

# 2. Setup Output Folder
output_folder = "journal_prominence_graphs"
os.makedirs(output_folder, exist_ok=True)

# 3. Helper function to plot and save individual figures
def plot_and_save_bar(data, title, y_limit, filename, bar_color):
    plt.figure(figsize=(8, 6)) # Create a new figure for each plot
    
    # Create the bar chart
    plt.bar(labels, data, color=bar_color, width=0.5)
    
    # Set titles and labels
    plt.title(title, fontsize=14)
    plt.ylabel('Scores', fontsize=12)
    plt.ylim(0, y_limit)
    
    # Add gridlines for readability
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    
    # Save the figure
    file_path = os.path.join(output_folder, filename)
    plt.savefig(file_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {file_path}")
    
    # Close the figure so the next one starts fresh
    plt.close()

# 4. Generate and Save the 4 Separate Figures

# Colors
color_comp = '#4C72B0'   # Blue for Completeness
color_incomp = '#C44E52' # Red for Inconsistency

# Plot 1: MSRVTT Completeness
plot_and_save_bar(
    data=msrvtt_completeness, 
    title='MSRVTT: Completeness by Variant', 
    y_limit=1.05, 
    filename='msrvtt_completeness.png', 
    bar_color=color_comp
)

# Plot 2: MSRVTT Inconsistency (Y-axis capped at 0.4)
plot_and_save_bar(
    data=msrvtt_inconsistency, 
    title='MSRVTT: Inconsistency by Variant', 
    y_limit=0.4, 
    filename='msrvtt_inconsistency.png', 
    bar_color=color_incomp
)

# Plot 3: MSVD Completeness
plot_and_save_bar(
    data=msvd_completeness, 
    title='MSVD: Completeness by Variant', 
    y_limit=1.05, 
    filename='msvd_completeness.png', 
    bar_color=color_comp
)

# Plot 4: MSVD Inconsistency (Y-axis capped at 0.4)
plot_and_save_bar(
    data=msvd_inconsistency, 
    title='MSVD: Inconsistency by Variant', 
    y_limit=0.4, 
    filename='msvd_inconsistency.png', 
    bar_color=color_incomp
)