import torch.nn as nn
import torch
import yaml
from models.model_caption_mplug import MPLUG
from models.tokenization_bert import BertTokenizer
from prominence_with_bbox import extract_key_frames_v4
from models.vit import interpolate_pos_embed, resize_pos_embed
from torchvision import transforms
from models.yolo_segmentation_appearance import yolov8_instance_segmentation_bbox
from PIL import Image
import argparse
# from conglomerate import conglomerate_sentences_v2
import pandas as pd
from ultralytics import YOLO 
import os


# Parse command line arguments for video processing configuration
parser = argparse.ArgumentParser(
    description='Process video frames and generate captions.'
)

parser.add_argument(
    '--video_number',
    type=str,
    default='0001',
    help='Video number to process'
)

parser.add_argument(
    '--save_img',
    type=bool,
    default=True,
    help='Flag to save images'
)

parser.add_argument(
    '--no_of_frames',
    type=int,
    default=8,
    help='Number of key frames to extract'
)

parser.add_argument(
    '--mode',
    type=str,
    default='rectified',
    help='Output mode'
)

parser.add_argument(
    '--video_dir',
    type=str,
    default='./dataset/MSRVTT/videos/all/',
    help='Directory containing the source videos (e.g. MSR-VTT videos/all)'
)

args = parser.parse_args()
# args = parser.parse_args()
# sample command to run the script:
# python model_inference.py --video_number 1530 --save_img True --no_of_frames 50 --mode rectified

# Extract command line parameters
video_number = args.video_number
save_img = args.save_img
no_of_frames = args.no_of_frames


#-------------- FRAME EXTRACTION --------------#
# Extract representative key frames from the video
# This function identifies semantically diverse frames instead of just sampling at regular intervals
video_path = os.path.join(args.video_dir, 'video'+video_number+'.mp4')
output_dir = "handpicked_key_frames_"+str(no_of_frames)
key_frames = extract_key_frames_v4(video_path,os.path.join(output_dir,video_number),save_img,threshold=30,max_frames=no_of_frames)
sub_folder = 'video'+video_number      
# Create list of image paths for the extracted key frames                                    
# images = ['./'+output_dir +'/'+ str(video_number) + '/key_frame_' + str(f) + '.jpg' for f in key_frames]

# Get class names as a list
# Load YOLOv8 model (COCO dataset)
yolo_model = YOLO("yolov8s.pt")
# Get class names as a list
YOLO_CLASSES = list(yolo_model.names.values())


#-------------- MPLUG MODEL INITIALIZATION --------------#
# Configure and initialize the mPLUG captioning model
config_path = './configs/caption_mplug_base.yaml'
config = yaml.load(open(config_path, 'r'), Loader=yaml.Loader)
# Set caption generation parameters
config["min_length"] = 8
config["max_length"] = 25
config["add_object"] = True
config["beam_size"] = 25
config['text_encoder'] = 'bert-base-uncased'
config['text_decoder'] = 'bert-base-uncased'
config['YOLO_CLASSES'] = YOLO_CLASSES

# Initialize tokenizer for text processing
mplug_tokenizer = BertTokenizer.from_pretrained('bert-base-uncased', do_lower_case=True)
config['vocab'] =  mplug_tokenizer.get_vocab()    #vocab length : 30521

# Initialize the mPLUG model with configuration
mPLUG_model = MPLUG(config=config, tokenizer=mplug_tokenizer)

# Load pretrained weights for the model
mPLUG_ckpt_path = './models/mplug_base.pth' # replace the path of your ckpt here
checkpoint = torch.load(mPLUG_ckpt_path, map_location='cuda')
state_dict = checkpoint['model']

# Calculate number of image patches based on vision transformer architecture
if config["clip_name"] == "ViT-B-16":
    num_patches = int(config["image_res"] * config["image_res"]/(16*16))
elif config["clip_name"] == "ViT-L-14":
   num_patches = int(config["image_res"] * config["image_res"]/(14*14))

if config["clip_name"] == "ViT-B-16":
    num_patches = int(config["image_res"] * config["image_res"]/(16*16))
elif config["clip_name"] == "ViT-L-14":
   num_patches = int(config["image_res"] * config["image_res"]/(14*14))

# Resize positional embeddings to match model configuration
pos_embed = nn.Parameter(torch.zeros(num_patches + 1, 768).float())
pos_embed = resize_pos_embed(state_dict['visual_encoder.visual.positional_embedding'].unsqueeze(0),
                                         pos_embed.unsqueeze(0))
state_dict['visual_encoder.visual.positional_embedding'] = pos_embed

# load and move the mPLUG-Large model to GPU
mPLUG_model.load_state_dict(state_dict, strict=False); # adding ; to avoid printing long messages
mPLUG_model = mPLUG_model.to('cuda').eval()

#-------------- IMAGE PREPROCESSING --------------#
# Define image transformation pipeline for mPLUG
mPLUG_transform = transforms.Compose([
    transforms.Resize((config['image_res'], config['image_res'])),
    transforms.ToTensor(),
    transforms.Normalize((0.48145466, 0.4578275, 0.40821073), 
                         (0.26862954, 0.26130258, 0.27577711)),
])


#-------------- CAPTION GENERATION LOOP --------------#
# Set caption generation mode (rectified uses object-constrained recursive generation)
modes = ['rectified']
image_frame_caption = []
images = ['./'+output_dir +'/9979''/key_frame_' + '0.jpg']
for image_path in images:
    img = Image.open(image_path).convert('RGB')
    print(f"Processing image: {image_path}")
    # run inference
    mplug_image = mPLUG_transform(img).unsqueeze(0) # [1, 3, image_res, image_res]
    mplug_image = mplug_image.to('cuda')
    _,_,_,_,_,_, pred_cls = yolov8_instance_segmentation_bbox(image_path, save_img=False, model_path='yolov8s.pt', threshold=0.6, output_dir='output_images')
    # print(pred_cls)
    # Handle output based on generation mode
    for mode in modes:
        # Generate captions with object awareness
        # The rectified mode uses recursive caption generation constrained by detected objects
        topk_ids = mPLUG_model(mplug_image, question= None, answer=None, train=False, pred_cls=pred_cls, mode=mode)
        print(mode," mode")
        if mode=='single':
            total_captions = 1
            curr_frame_caption = mplug_tokenizer.decode(topk_ids[0]).replace("[SEP]", "").replace("[CLS]", "").replace("[PAD]", "").strip()
            # break
        else: 
            total_captions = len(topk_ids[0])
            # Collect just the first caption for each frame
            # This is a placeholder; you can modify this to collect all captions if needed
            # print(topk_ids)
            image_frame_caption.append(mplug_tokenizer.decode(topk_ids[0][0]['tokens']).replace("[SEP]", "").replace("[CLS]", "").replace("[PAD]", "").strip())


            # for i in range(total_captions):
            #     curr_frame_caption = mplug_tokenizer.decode(topk_ids[0][i]['tokens']).replace("[SEP]", "").replace("[CLS]", "").replace("[PAD]", "").strip()
            #     image_frame_caption.append(curr_frame_caption)
        torch.cuda.empty_cache()

print(image_frame_caption)
#-------------- CAPTION CONSOLIDATION --------------#
# Combine individual frame captions into coherent video descriptions
# The conglomerate function likely groups similar captions and creates summary descriptions
exit()
final_captions = conglomerate_sentences_v2(image_frame_caption, objects=None, num_responses=3)

# Output the final consolidated captions
for caption in final_captions:
    print(caption)

#-------------- GENERATING GIF FROM MP4 --------------#
from moviepy.video.io.VideoFileClip import VideoFileClip
# Load the video file
video = VideoFileClip(video_path)

# Convert to GIF
video.write_gif(f"./gifs/{video_number}.gif", fps=15)

print(f"Conversion complete. GIF saved as ./gifs/{video_number}.gif")