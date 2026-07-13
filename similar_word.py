# import nltk
# from nltk.corpus import stopwords
# from nltk.tokenize import word_tokenize
# import gensim.downloader as api
# import numpy as np


# # from ultralytics import YOLO

# # model = YOLO('yolov8n.pt')
# # class_list = list(model.names.values())
# # print(class_list)


# # YOLOv8 COCO class names (80 classes) [7][11]
# yolov8_classes = [
#     'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
#     'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
#     'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
#     'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
#     'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
#     'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
#     'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake',
#     'chair', 'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop',
#     'mouse', 'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
#     'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
# ]

# from sentence_transformers import SentenceTransformer, util
# import nltk
# from nltk.tokenize import word_tokenize
# import numpy as np

# # Download tokenizer if needed
# nltk.download('punkt')

# # 1. Load pre-trained SBERT model
# model = SentenceTransformer('all-MiniLM-L6-v2')  # Light and fast, great accuracy


# # 3. Tokenize the input sentence
# input_sentence = "A person riding a bicycle while holding a smartphone and wearing a backpack"

# # input_sentence = "She drove her automobile to the city center with her man."
# tokens = word_tokenize(input_sentence.lower())

# # 4. Encode class words and input sentence tokens
# class_embeddings = model.encode(yolov8_classes, convert_to_tensor=True)
# token_embeddings = model.encode(tokens, convert_to_tensor=True)

# # 5. Compute cosine similarity between each token and class list
# cos_sim = util.cos_sim(token_embeddings, class_embeddings)

# # 6. Set similarity threshold (e.g., 0.7)
# threshold = 0.7
# matched_tokens = []

# for i, token in enumerate(tokens):
#     sim_scores = cos_sim[i]
#     max_score = sim_scores.max().item()
#     if max_score >= threshold:
#         matched_tokens.append((token, yolov8_classes[sim_scores.argmax().item()], round(max_score, 3)))

# print("Matched tokens with synonyms from class list:")
# for match in matched_tokens:
#     print(f"Token: {match[0]}, Class Word: {match[1]}, Similarity: {match[2]}")

# set_of_classes = set(match[1] for match in matched_tokens)
# print("\nSet of detected classes:", set_of_classes)


from sentence_transformers import SentenceTransformer, util
import nltk
from nltk.tokenize import word_tokenize

class SentenceToClassMatcher:
    def __init__(self, class_list, model_name='all-MiniLM-L6-v2'):
        """
        Initialize the model, tokenizer, and class list.
        Args:
            class_list: List of class words (e.g., yolov8_classes)
            model_name: Name of the SentenceTransformer model (default: 'all-MiniLM-L6-v2')
        """
        # Download NLTK tokenizer if needed
        nltk.download('punkt', quiet=True)
        self.model = SentenceTransformer(model_name)
        self.class_list = class_list
        self.class_embeddings = self.model.encode(self.class_list, convert_to_tensor=True)

    def get_matching_classes(self, input_sentence, threshold=0.5):
        """
        Get set of classes that match tokens in the input sentence.
        Args:
            input_sentence: Input sentence to analyze
            threshold: Similarity threshold (default: 0.7)
        Returns:
            set_of_classes: Set of class words matched above threshold
        """
        # Tokenize the input sentence
        tokens = word_tokenize(input_sentence.lower())
        token_embeddings = self.model.encode(tokens, convert_to_tensor=True)

        # Compute cosine similarity
        cos_sim = util.cos_sim(token_embeddings, self.class_embeddings)

        matched_tokens = []
        for i, token in enumerate(tokens):
            sim_scores = cos_sim[i]
            max_score = sim_scores.max().item()
            if max_score >= threshold:
                matched_tokens.append((token, self.class_list[sim_scores.argmax().item()], round(max_score, 3)))

        # Optional: Print matches for debugging
        # print("Matched tokens with synonyms from class list:")
        # for match in matched_tokens:
        #     print(f"Token: {match[0]}, Class Word: {match[1]}, Similarity: {match[2]}")

        set_of_classes = set(match[1] for match in matched_tokens)
        # print("\nSet of detected classes:", set_of_classes)
        return set_of_classes
