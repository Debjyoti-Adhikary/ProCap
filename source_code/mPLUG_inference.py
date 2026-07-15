import torch.nn as nn
import torch
import yaml
from models.model_caption_mplug import MPLUG
from models.tokenization_bert import BertTokenizer
from models.vit import interpolate_pos_embed, resize_pos_embed
from torchvision import transforms
# from torchvision.transforms.functional import InterpolationMode
from PIL import Image
# Load the config file



class mPLUG_infer:
	def __init__(self,config_path):
		self.config = yaml.load(open(config_path, 'r'), Loader=yaml.Loader)
		self.config["min_length"] = 8
		self.config["max_length"] = 25
		self.config["add_object"] = True
		self.config["beam_size"] = 5
		self.config['text_encoder'] = 'bert-base-uncased'
		self.config['text_decoder'] = 'bert-base-uncased'
		self.mplug_tokenizer = BertTokenizer.from_pretrained('bert-base-uncased', do_lower_case=True)
		self.mPLUG_model = MPLUG(config=self.config, tokenizer=self.mplug_tokenizer)

		self.mPLUG_ckpt_path = './models/mplug_base.pth' # replace the path of your ckpt here
		self.checkpoint = torch.load(self.mPLUG_ckpt_path, map_location='cpu')
		self.state_dict = self.checkpoint['model']

		# reshape positional embedding to accomodate for image resolution change
		# ref: https://github.com/alibaba/AliceMind/blob/main/mPLUG/caption_mplug.py#L227
		if self.config["clip_name"] == "ViT-B-16":
		    self.num_patches = int(self.config["image_res"] * self.config["image_res"]/(16*16))
		elif self.config["clip_name"] == "ViT-L-14":
		   self.num_patches = int(self.config["image_res"] * self.config["image_res"]/(14*14))

		self.pos_embed = nn.Parameter(torch.zeros(self.num_patches + 1, 768).float())

		self.pos_embed = resize_pos_embed(self.state_dict['visual_encoder.visual.positional_embedding'].unsqueeze(0),
		                                         self.pos_embed.unsqueeze(0))
		self.state_dict['visual_encoder.visual.positional_embedding'] = self.pos_embed

		# load and move the mPLUG-Large model to GPU
		self.mPLUG_model.load_state_dict(self.state_dict, strict=False); # adding ; to avoid printing long messages
		self.mPLUG_model = self.mPLUG_model.to('cuda').eval();

		# define preprocess function
		self.mPLUG_transform = transforms.Compose([
		    transforms.Resize((self.config['image_res'], self.config['image_res'])),
		    transforms.ToTensor(),
		    transforms.Normalize((0.48145466, 0.4578275, 0.40821073), 
		                         (0.26862954, 0.26130258, 0.27577711)),
		])


	def infer(self,img_path):

		# load image
		# img_path = 'dog.jpg' # path to your image here
		image = Image.open(img_path).convert('RGB')

		# run inference
		mplug_image = self.mPLUG_transform(image).unsqueeze(0) # [1, 3, image_res, image_res]
		mplug_image = mplug_image.to('cuda')
		    
		topk_ids, topk_probs = self.mPLUG_model(mplug_image, None, train=False)
		    
		output_caption = self.mplug_tokenizer.decode(topk_ids[0][0]).replace("[SEP]", "").replace("[CLS]", "").replace("[PAD]", "").strip()

		return output_caption
	
