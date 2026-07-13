from __future__ import print_function
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import math
import json
import gensim

class TextGenerator(object):
    """
    Uses a model to translate a batch of sentences.
    Args:
       model (:obj:`onmt.modules.NMTModel`):
          NMT model to use for translation
       fields (dict of Fields): data fields
       beam_size (int): size of beam to use
       n_best (int): number of translations produced
       max_length (int): maximum length output to produce
       global_scores (:obj:`GlobalScorer`):
         object to rescore final translations
       copy_attn (bool): use copy attention during translation
       cuda (bool): use cuda
       beam_trace (bool): trace beam search for debugging
       logger(logging.Logger): logger.
    """

    def __init__(self,
                 args,
                 model,
                 symbols=None,
                 global_scorer=None,
                 logger=None,
                 dump_beam=""):
        self.alpha = 0.6
        
        self.logger = logger
        # self.cuda = args.visible_gpus != '-1'
        self.cuda = (torch.cuda.device_count() > 0)

        self.args = args
        self.model = model
        #TODO  generator
        #self.generator = self.model.generator
        self.vocab = args['vocab']
        self.symbols = symbols
        self.start_token = 101 #['[PAD]']
        self.end_token = 102  #'[PAD]']102
        self.YOLO_CLASSES = args['YOLO_CLASSES']
        self.global_scorer = global_scorer
        self.beam_size = args['beam_size']
        self.min_length = args['min_length']
        self.max_length = args['max_length']

        self.dump_beam = dump_beam

        # for debugging
        self.beam_trace = self.dump_beam != ""
        self.beam_accum = None
        # print("VOCAB", self.vocab)
        # print(self.vocab)
        # exit()
        # self.yolo_embeddings = {cls: get_word2vec(cls) for cls in self.YOLO_CLASSES}
        # self.vocab_embeddings = {word: get_word2vec(word) for word in self.vocab}
        self.word2vec_model = gensim.models.KeyedVectors.load_word2vec_format('./models/GoogleNews-vectors-negative300.bin', binary=True)
        self.vocab_to_yolo = self.get_yolo_synonym(self.vocab.keys(), self.YOLO_CLASSES)
        # OLD VERSION OF idx2word: self.idx2word = {idx: word for word, idx in self.vocab.items()}

        #recent change in idx2word on 2nd april
        self.idx2word = [token for token, _ in sorted(self.vocab.items(), key=lambda x: x[1])]



        if self.beam_trace:
            self.beam_accum = {
                "predicted_ids": [],
                "beam_parent_ids": [],
                "scores": [],
                "log_probs": []}    

    def get_yolo_synonym(self, vocab, YOLO_CLASSES, similarity_threshold = 0.6):
        """
        Creates a mapping dictionary from vocabulary words to their most semantically similar
        YOLO class based on Word2Vec embeddings.
        
        Args:
            vocab: List or set of vocabulary words to map
            YOLO_CLASSES: List of YOLO class names
            similarity_threshold: Minimum cosine similarity for a word to be considered a match
            
        Returns:
            Dictionary mapping each vocabulary word to its corresponding YOLO class,
            or None if no sufficiently similar class exists
        """
        # vocab = {k: v for k, v in vocab.items() if k.isalpha()}
        # Precompute YOLO class embeddings with special handling for multi-word classes
        yolo_embeddings = {}
        for cls in YOLO_CLASSES:
            if ' ' in cls:
                # For multi-word classes, compute average of constituent word vectors
                words = cls.split()
                vectors = []
                for word in words:
                    if word in self.word2vec_model:
                        vectors.append(self.word2vec_model[word])
                if vectors:
                    # Convert NumPy array to PyTorch tensor
                    avg_vector = np.mean(vectors, axis=0)
                    yolo_embeddings[cls] = torch.tensor(avg_vector, dtype=torch.float)
            elif cls in self.word2vec_model:
                # Convert NumPy array to PyTorch tensor
                yolo_embeddings[cls] = torch.tensor(self.word2vec_model[cls], dtype=torch.float)
        
        # Create mapping dictionary for the entire vocabulary
        vocab_to_yolo = {}
        
        for word in vocab:
            # Handle words not in Word2Vec vocabulary
            if word not in self.word2vec_model:
                vocab_to_yolo[word] = None
                continue
                
            # Convert NumPy array to PyTorch tensor
            word_tensor = torch.tensor(self.word2vec_model[word], dtype=torch.float)
            best_match = None
            best_similarity = similarity_threshold  # Initial threshold
            
            # Find most similar YOLO class through cosine similarity
            for cls, cls_tensor in yolo_embeddings.items():
                # Add batch dimension for cosine_similarity
                similarity = torch.cosine_similarity(
                    word_tensor.unsqueeze(0),
                    cls_tensor.unsqueeze(0)
                ).item()  # Extract scalar value
                
                if similarity > best_similarity:
                    best_similarity = similarity
                    best_match = cls
            
            vocab_to_yolo[word] = best_match
        
        return vocab_to_yolo

    def translate_batch_scst(self, encoder_inputs, pred_cls,mode):
        # return self._fast_translate_single(encoder_inputs, self.max_length, min_length=self.min_length, do_sample=do_sample)
        if mode=='single':
            return self._fast_translate_single(encoder_inputs, self.max_length, min_length=self.min_length)
        elif mode=='branch':
            return self._fast_translate_branched(encoder_inputs, self.max_length, min_length=self.min_length)
        elif mode=='rectified':
            return self._fast_translate_rectified(encoder_inputs, pred_cls, self.max_length, min_length=self.min_length)
        else:
            raise ValueError(f"Invalid translation mode: {mode}")
        
    def _fast_translate_single(self,
                               encoder_inputs,
                               max_length,
                               min_length=0,
                               do_sample=False):
        src_features, padding_mask = encoder_inputs
        device = src_features.device
        batch_size = src_features.size(0)
        print("baseline captioning...")
        alive_seq = torch.full(
            [batch_size, 1],
            self.start_token,
            dtype=torch.long,
            device=device)

        for step in range(max_length):
            dec_feat_seq = self.model(
                alive_seq, 
                encoder_hidden_states=src_features,
                encoder_attention_mask=padding_mask,
                return_dict=True
            ).logits[:, -1, :]

            if step < min_length:
                dec_feat_seq[:, self.end_token] = -1e20

            if do_sample:
                probs = F.softmax(dec_feat_seq / self.temperature, dim=-1)
                next_tokens = torch.multinomial(probs, num_samples=1)
            else:
                next_tokens = dec_feat_seq.argmax(-1, keepdim=True)

            alive_seq = torch.cat([alive_seq, next_tokens], dim=-1)
            
            if (next_tokens == self.end_token).all():
                break

        return alive_seq        

    def _fast_translate_branched(
            self,
            encoder_inputs,
            max_length,
            min_length=0,
            threshold=0.3,
            max_branches=5):
        src_features, padding_mask = encoder_inputs
        device = src_features.device
        batch_size = src_features.size(0)
        print("generating captions' tree...")
        def recursive_decode(seq, states, step, pred_cls):
            if step >= max_length or seq[-1] == self.end_token:
                return [{
                    'tokens': seq.tolist(),
                    'score': sum(self.model(seq.unsqueeze(0), 
                                            encoder_hidden_states=src_features,
                                            encoder_attention_mask=padding_mask,
                                            return_dict=True).logits[0, i, seq[i+1]] for i in range(len(seq)-1))
                }]
            
            dec_out = self.model(
                seq.unsqueeze(0),
                encoder_hidden_states=src_features,
                encoder_attention_mask=padding_mask,
                return_dict=True
            ).logits[:,-1,:]
            
            top_vals, top_ids = torch.topk(dec_out[0], max_branches)
            valid_mask = (top_vals >= (top_vals.max() - threshold))
            candidates = top_ids[valid_mask]
            
            results = []
            for cand in candidates:
                new_seq = torch.cat([seq, cand.unsqueeze(0)])
                results.extend(recursive_decode(new_seq, states, step + 1, pred_cls))
            
            return results

        initial_seq = torch.full([1], self.start_token, dtype=torch.long, device=device)
        all_results = []
        
        for i in range(batch_size):
            batch_results = recursive_decode(initial_seq, None, 0, None)
            all_results.append(batch_results)

        return all_results    

    def _fast_translate_rectified(
            self,
            encoder_inputs,
            pred_cls,  # List of dicts: [{'class': str, 'confidence': float, 'appearance': float}]
                       # as produced by yolov8_instance_segmentation_bbox (detections output)
            max_length,
            min_length=0,
            threshold=0.3,
            max_branches=5,
            similarity_threshold=0.6,
            lm_weight=0.5,
            conf_weight=0.3,
            app_weight=0.2):
        """
        Rectified beam-tree decoding where candidate tokens at each step are
        shortlisted by a composite weight that fuses three signals:

        ── Formula ──────────────────────────────────────────────────────────────
        For each candidate token c drawn from the top-K logits:

            w(c) = α · log p_LM(c)
                 + β · log( conf(c) + ε )
                 + γ · log( app(c)  + ε )

        where:
          p_LM(c)  = softmax over the candidate pool of the raw decoder logits.
                     Converts logits to a proper probability distribution restricted
                     to the local candidate pool (no full-vocab normalisation needed).
          conf(c)  = YOLO detection confidence of the class semantically matched to c
                     (via vocab_to_yolo). Set to 1.0 for non-YOLO tokens so their
                     log contribution is 0 (no bias in either direction).
          app(c)   = appearance score = obj_area / frame_area for the matched class.
                     Set to 1.0 for non-YOLO tokens.
          ε        = 1e-8  (numerical guard against log(0))
          α, β, γ  = lm_weight, conf_weight, app_weight  (default 0.5 / 0.3 / 0.2)

        ── Statistical Justification ────────────────────────────────────────────
        The formula is a LOG-LINEAR MODEL (maximum-entropy / exponential-family
        combination), the standard for multi-feature scoring in NLP:

        [1] Och & Ney (2002) "Discriminative Training and Maximum Entropy Models
            for Statistical Machine Translation" — introduced log-linear feature
            combination for decoder search; each feature contributes independently
            in log-probability space.

        Each term has a distinct probabilistic role:

        1. LM score  α · log p_LM(c)
           The *prior* over next tokens given the generation context. Captures
           both syntactic fluency and semantic coherence. Highest weight because
           the base task is language generation.

        2. Detection confidence  β · log conf(c)
           Acts as a *likelihood* term: how strongly does the visual evidence
           support the presence of this object class? Analogous to the observation
           probability P(evidence | class) in an HMM, or the sensor reliability
           weight in Bayesian sensor fusion. Higher confidence = stronger visual
           grounding signal.

        3. Appearance score  γ · log app(c)
           Acts as a *visual saliency prior*: larger objects occupy more of the
           frame and are empirically more likely to be foregrounded linguistically.
           Grounded in:
           • Itti & Koch (2001) "Computational Modelling of Visual Attention" —
             saliency as a spatial prior for visual processing.
           • Xu et al. (2015) "Show, Attend and Tell" — attention in captioning
             concentrates on visually dominant regions.
           Lowest weight because object size is an indirect proxy; a small but
           critical object may matter more than a large background region.

        Why log-linear and not arithmetic combination?
        • Multiplicative interaction: a near-zero score in *any* factor suppresses
          the candidate. We do not want a purely fluent but visually ungrounded
          token to win just because p_LM is high.
        • Heterogeneous scales: probabilities, area fractions, and logits all live
          on different scales; the log maps them to a common additive space.
        • Product-of-Experts (Hinton, 2002): each expert (LM, detector, saliency)
          contributes independently; the joint is proportional to the product of
          their probabilities, i.e., the sum of their log-probs.
        • Minimum-bias interpolation (Jaynes, 1957 maximum entropy principle):
          the log-linear model is the least-biased way to combine independent
          probabilistic sources when only their individual distributions are known.

        The default weight triplet (0.5, 0.3, 0.2) reflects the priority ordering
        LM > confidence > appearance. They should ideally be tuned via minimum
        error rate training (Och, 2003) or grid search on a held-out set.
        ─────────────────────────────────────────────────────────────────────────
        """
        src_features, padding_mask = encoder_inputs
        device = src_features.device
        batch_size = src_features.size(0)

        # ── Input normalisation ───────────────────────────────────────────────
        # Support both the legacy format (list of class-name strings, no scores)
        # and the new format (list of dicts with 'class', 'confidence',
        # 'appearance'). When strings are passed, confidence and appearance both
        # default to 1.0 so their log contribution is 0 — purely neutral, and
        # the weighted formula degrades gracefully to the LM score alone.
        def _normalise_pred_cls(raw):
            if not raw:
                return []
            if isinstance(raw[0], str):
                return [{'class': cls, 'confidence': 1.0, 'appearance': 1.0}
                        for cls in raw]
            return raw   # already list-of-dicts

        pred_cls = _normalise_pred_cls(pred_cls)

        EPS = 1e-8
        # Candidate pool size: draw 4× max_branches so the weighted re-ranking
        # has enough material even after pruning absent YOLO classes.
        POOL_SIZE = max_branches * 4

        # ── Pre-compute class_info once (constant for the entire decode) ──────
        # Multiple detections of the same class are merged by taking the max
        # confidence and max appearance (most salient / most certain instance).
        class_info = {}
        for det in pred_cls:
            cls_name = det['class']
            c, a = det['confidence'], det['appearance']
            if cls_name in class_info:
                prev_c, prev_a = class_info[cls_name]
                class_info[cls_name] = (max(prev_c, c), max(prev_a, a))
            else:
                class_info[cls_name] = (c, a)
        active_class_set = set(class_info.keys())

        # ──────────────────────────────────────────────────────────────────────
        # ITERATIVE BEAM SEARCH
        # ──────────────────────────────────────────────────────────────────────
        # Complexity comparison
        #   Old (recursive tree):  O(max_branches ^ max_length)  ≈ 5^25 ≈ 74 T nodes
        #   New (beam search):     O(beam_size   × max_length)   ≈ 5×25 = 125 forward passes
        #
        # Key insight: instead of branching from every hypothesis independently,
        # we maintain a flat list of the globally best `max_branches` partial
        # sequences and prune at every step.  Only the top-k survive regardless
        # of which parent they came from.
        # ──────────────────────────────────────────────────────────────────────

        all_results = []

        for i in range(batch_size):
            # Slice encoder output for this sample: (1, src_len, hidden)
            sample_features = src_features[i].unsqueeze(0)
            sample_mask     = padding_mask[i].unsqueeze(0)

            # Each beam: {'tokens': list[int], 'score': float}
            # Score accumulates the per-step composite log-linear weight.
            beams     = [{'tokens': [self.start_token], 'score': 0.0}]
            completed = []

            for step in range(max_length):
                if not beams:
                    break

                # ── Batched forward pass over all active beams ────────────────
                # Stack token sequences: all beams are the same length at every
                # step because they advance in lock-step.
                seqs = torch.tensor(
                    [b['tokens'] for b in beams],
                    dtype=torch.long, device=device
                )                                          # (n_active, step+1)

                n_active = seqs.size(0)
                # Expand encoder output once to match n_active beams
                exp_features = sample_features.expand(n_active, -1, -1)
                exp_mask     = sample_mask.expand(n_active, -1)

                with torch.no_grad():
                    dec_out = self.model(
                        seqs,
                        encoder_hidden_states=exp_features,
                        encoder_attention_mask=exp_mask,
                        return_dict=True
                    ).logits[:, -1, :]                     # (n_active, vocab_size)

                # ── Score every (beam × candidate) pair ───────────────────────
                all_candidates = []   # (cumulative_score, token_list)

                for bi, beam in enumerate(beams):
                    top_vals, top_ids = torch.topk(dec_out[bi], POOL_SIZE)
                    p_lm = F.softmax(top_vals, dim=0)      # local normalisation

                    for j in range(len(top_ids)):
                        word      = self.idx2word[top_ids[j].item()]
                        yolo_class = self.vocab_to_yolo.get(word)

                        # Validity gate — same as before
                        if yolo_class and yolo_class not in active_class_set:
                            continue

                        if yolo_class and yolo_class in class_info:
                            conf, app = class_info[yolo_class]
                        else:
                            conf, app = 1.0, 1.0

                        # w(c) = α·log p_LM(c) + β·log conf(c) + γ·log app(c)
                        w = (lm_weight   * math.log(p_lm[j].item() + EPS)
                           + conf_weight * math.log(conf + EPS)
                           + app_weight  * math.log(app  + EPS))

                        all_candidates.append((
                            beam['score'] + w,             # accumulated score
                            beam['tokens'] + [top_ids[j].item()]
                        ))

                if not all_candidates:
                    # All candidates pruned (no valid YOLO classes in scene);
                    # carry current beams forward unchanged.
                    completed.extend(beams)
                    break

                # ── Global top-k pruning ──────────────────────────────────────
                # Sort all (beam × candidate) pairs by cumulative score and keep
                # only the best max_branches — this is what makes beam search
                # polynomial instead of exponential.
                all_candidates.sort(key=lambda x: -x[0])
                top_candidates = all_candidates[:max_branches]

                # ── Route: completed vs still-active ─────────────────────────
                beams = []
                for score, tokens in top_candidates:
                    if tokens[-1] == self.end_token or len(tokens) >= max_length:
                        completed.append({'tokens': tokens, 'score': score})
                    else:
                        beams.append({'tokens': tokens, 'score': score})

            # Drain any beams still active at max_length
            completed.extend(beams)

            # Return best-first (highest cumulative composite score)
            completed.sort(key=lambda x: -x['score'])
            all_results.append(completed)

        return all_results
    
    def _fast_translate_rectified_v2(
            self,
            encoder_inputs,
            pred_cls,
            max_length,
            min_length=0,
            threshold=0.3,
            max_branches=5,
            similarity_threshold=0.6):
            src_features, padding_mask = encoder_inputs
            device = src_features.device
            batch_size = src_features.size(0)

            # Precompute vocabulary mapping tensors
            vocab_values = torch.tensor(list(self.vocab.values()), device=device)
            idx2word_mapping = torch.tensor([self.vocab[w] for w in self.idx2word], device=device)

            def recursive_decode(seq, states, step, active_pred_cls):
                # Ensure 2D tensor shape for model input
                if seq.dim() == 1:
                    seq = seq.unsqueeze(0)  # Add batch dimension
                    
                if step >= max_length or (seq[0, -1] == self.end_token).any():
                    return [{
                        'tokens': seq[0].tolist(),
                        'score': self._calculate_sequence_score(seq, src_features, padding_mask)
                    }]

                # Model forward pass with proper tensor dimensions
                dec_out = self.model(
                    seq,
                    encoder_hidden_states=src_features.expand(seq.size(0), -1, -1),
                    encoder_attention_mask=padding_mask.expand(seq.size(0), -1),
                    return_dict=True
                ).logits[:, -1, :]

                # Batch-aware candidate selection
                top_vals, top_ids = torch.topk(dec_out, max_branches*2, dim=1)
                valid_mask = (top_vals >= (top_vals.max(dim=1, keepdim=True).values - threshold))
                
                # Vectorized class validation
                candidate_words = idx2word_mapping[top_ids.flatten()].view(top_ids.shape)
                yolo_classes = torch.stack([self.vocab_to_yolo.get(w.item(), '') for w in candidate_words.flatten()]).view(candidate_words.shape)

                # Batch processing of valid candidates
                valid_candidates = []
                new_pred_cls_batch = []
                for i in range(batch_size):
                    valid_mask = torch.isin(yolo_classes[i], active_pred_cls[i]) | (yolo_classes[i] == '')
                    candidates = top_ids[i][valid_mask[i]][:max_branches]
                    
                    # Update class constraints
                    used_classes = torch.unique(yolo_classes[i][valid_mask[i]])
                    new_pred_cls = [c for c in active_pred_cls[i] if c not in used_classes]
                    
                    valid_candidates.append(candidates)
                    new_pred_cls_batch.extend([new_pred_cls]*len(candidates))

                # Parallel sequence expansion
                expanded_seqs = []
                for i, candidates in enumerate(valid_candidates):
                    if len(candidates) > 0:
                        seq_expanded = seq[i].unsqueeze(0).repeat(len(candidates), 1)
                        expanded_seqs.append(torch.cat([seq_expanded, candidates.unsqueeze(1)], dim=1))
                
                if not expanded_seqs:
                    return []

                # Recursive batch processing
                new_seqs = torch.cat(expanded_seqs, dim=0)
                return recursive_decode(new_seqs, states, step+1, new_pred_cls_batch)

            # Initialize with proper batch dimensions
            initial_seq = torch.full((batch_size, 1), self.start_token, 
                                dtype=torch.long, device=device)
            
            all_results = recursive_decode(initial_seq, None, 0, copy.deepcopy(pred_cls))
            return self._format_results(all_results, batch_size)

    def _calculate_sequence_score(self, seq, src_features, padding_mask):
        with torch.no_grad():
            logits = self.model(
                seq,
                encoder_hidden_states=src_features,
                encoder_attention_mask=padding_mask,
                return_dict=True
            ).logits[0]
        return logits[:-1].gather(1, seq[0, 1:].unsqueeze(1)).sum().item()

    def _format_results(self, results, batch_size):
        formatted = [[] for _ in range(batch_size)]
        for idx, res in enumerate(results):
            formatted[idx % batch_size].append(res)
        return formatted