# ProCap: Prominence-guided Object Rectification for Faithful Video Captioning

Official code release for **"ProCap: Prominence-guided Object Rectification for Faithful Video Captioning"**
(Debjyoti Das Adhikary, Aritra Hazra, Partha Pratim Chakrabarti — IIT Kharagpur).
The paper PDF is included in this repository: [`Prominence_Aware_Rectification_for_Video_Captioning_12_7.pdf`](./Prominence_Aware_Rectification_for_Video_Captioning_12_7.pdf).

## Abstract

Improving video captioning quality typically demands retraining large vision-language models, an
expensive and often impractical requirement. Existing training-free alternatives instead ground
captions in detected objects to curb hallucination, but apply only a single, fixed correction pass
without prioritizing which objects matter most, leaving semantically significant content omitted.
We propose a **prominence-aware, iterative post-hoc rectification framework** that overcomes both
limitations without modifying the underlying captioning model's parameters: a lightweight scoring
mechanism ranks detected objects by spatial saliency, temporal persistence, and relational dynamics,
and an iterative, prompt-driven refinement loop uses this ranking to progressively inject missing
yet contextually relevant objects into the caption over multiple rounds. We validate the framework
on MSVD and MSR-VTT using object-grounded automatic metrics, a 110-participant human study, and
qualitative comparison against ChatGPT and Gemini; in human evaluation, the framework raises
perceived completeness by up to 48% and reduces hallucination by up to 45% relative to a strong
pretrained captioning baseline, all without retraining or reference captions.

## Pipeline overview

ProCap extends [ReCap](https://doi.org/10.1007/978-981-96-0966-6_23)'s two-stage, frame-level
rectification pipeline (mPLUG captioning + YOLOv8 grounding) with two new stages: a **prominence
scoring** mechanism that ranks detected objects by Appearance × (Presence + Dynamics − Presence·Dynamics),
and an **iterative refinement loop** that repeatedly re-prompts an LLM to inject missing high-prominence
objects into the video-level caption until the semantic gap closes or a fixed number of iterations is
reached.

```
Video ─▶ Key-frame extraction ─▶ mPLUG recursive captioning ─▶ YOLOv8 rectification (per frame)
                                                                        │
                                                                        ▼
                                         Prominence-aware object scoring (Appearance / Presence / Dynamics)
                                                                        │
                                                                        ▼
                              Prompt-driven fusion (short / medium / long) ─▶ Iterative refinement loop
                                                                        │
                                                                        ▼
                                                     Final rectified caption + evaluation
```

## Repository layout

Only the Python source actually needed to reproduce the pipeline is published here (see
[Known gaps](#known-gaps--reproducibility-notes) for what was intentionally left out and why).

| Stage | Files | Purpose |
|---|---|---|
| **Data prep** | `dataset_divide.py`, `dataset_reduction.py`, `filter_csv_data.py` | Split/merge/clean the per-video captions CSV that flows through the rest of the pipeline. |
| **Captioning backbone** | `mPLUG_inference.py`, `model_inference.py`, `model_inference_prominence.py`, `models/` | Loads the frozen, pretrained mPLUG checkpoint and runs recursive, object-constrained ("rectified") caption decoding on a video's key frames. `models/` is the mPLUG model package (vision transformer, fusion/decoder, CLIP visual backbone, object-aware text generator). |
| **Frame-level rectification** | `object_adder.py`, `models/yolo_segmentation.py`, `models/yolo_segmentation_appearance.py` | Runs YOLOv8 over extracted key frames and attaches detected object classes to each frame caption. |
| **Prominence-aware object scoring** | `object_prominence2.py`, `prominence_calculator.py`, `prominence_with_bbox.py` | Implements Definitions III.1–III.4 of the paper: per-instance Appearance / Presence / Dynamics scoring and the fused prominence score Π(oᵢ), plus key-frame extraction and bounding-box visualization. |
| **LLM-based caption fusion & iterative refinement** | `conglomerate.py`, `conglomerate_batch_creation.py`, `ai_conversion.py`, `prominence_inference.py`, `prominence_batch_creation.py`, `prominence_batch_creation_medium.py`, `prominence_batch_creation_long.py`, `prominence_iterative_batch_creation.py`, `similar_word.py` | Fuses per-frame captions into short/medium/long video-level captions via the OpenAI Batch API, and runs the iterative missing-object refinement loop described in Algorithm 1 / Section III-C. |
| **Evaluation** | `video_caption_metrics.py`, `metrics_calculation_prominence.py`, `metrics_calculation_iterative.py`, `baseline_metrics.py`, `ROUGE_Calculation.py`, `CIDER_calculation.py` | Object-grounded Temporal Completeness / Temporal Inconsistency (Defs. IV.1–IV.2), plus standard BLEU/METEOR/ROUGE-L/CIDEr. `video_caption_metrics.py` and `metrics_calculation_iterative.py` are the most complete, CLI-driven entry points. |
| **Figures** | `prominence_visualization.py` | Regenerates the paper's completeness/inconsistency bar charts from the reported numbers. |

## Setup

### 1. Environment

```bash
git clone https://github.com/Debjyoti-Adhikary/ProCap.git
cd ProCap
python -m venv venv && source venv/bin/activate   # or venv\Scripts\activate on Windows
pip install -r requirements.txt
```

`pycocoevalcap`'s METEOR scorer additionally requires a local **Java 1.8+** runtime on `PATH`.
NLTK data (`wordnet`, `omw-1.4`, `punkt`) is auto-downloaded on first run of the evaluation scripts.

### 2. Pretrained weights (not included — too large for GitHub)

| File | Target path | Source |
|---|---|---|
| mPLUG base checkpoint | `models/mplug_base.pth` | Trained following the original [mPLUG-2](https://github.com/X-PLUG/mPLUG-2) protocol/hyperparameters; reused unchanged from our prior [ReCap](https://doi.org/10.1007/978-981-96-0966-6_23) work. Not retrained for this paper. |
| CLIP ViT-B/16 visual backbone | `models/ViT-B-16.tar` and `models/clip/ViT-B-16.tar` | Converted CLIP checkpoint, see the [mPLUG-2](https://github.com/X-PLUG/mPLUG-2) repo for the conversion/download script. |
| Google News word2vec vectors | `models/GoogleNews-vectors-negative300.bin` | [Google's word2vec `GoogleNews-vectors-negative300.bin.gz`](https://code.google.com/archive/p/word2vec/) (used by `models/reframe_predictor_appearance.py` for object/word similarity during rectified decoding — this is a genuine runtime dependency of the core inference path, not just an offline tool). |
| YOLOv8 detection weights | e.g. `yolov8s.pt` / `yolov8n.pt` (repo root, or pass `--model`) | Auto-downloaded by `ultralytics` on first use, or from the [Ultralytics releases](https://github.com/ultralytics/assets/releases). |

### 3. API keys (LLM caption fusion / iterative refinement stages only)

```bash
export OPENAI_API_KEY="..."      # conglomerate*.py, prominence_batch_creation*.py, prominence_iterative_batch_creation.py
export TOGETHER_API_KEY="..."    # optional, only for the Together/Llama-3 experiment path
```

All scripts read these from the environment; no keys are hardcoded in this repository.

### 4. Datasets

Evaluated on [MSR-VTT](https://www.microsoft.com/en-us/research/publication/msr-vtt-a-large-video-description-dataset-for-bridging-video-and-language/)
(6,513 train / 497 val / 2,990 test) and [MSVD](https://www.cs.utexas.edu/users/ml/clamp/videoDescription/)
(1,200 train / 100 val / 670 test). Download the videos separately and point the scripts at your
local copy — see [Known gaps](#known-gaps--reproducibility-notes) below.

## Usage

Most scripts operate on a shared CSV schema (`video_id, caption, mplug_caption, video_path,
KEY_FRAME_PATHS, short_caption, long_caption, metadata, ...`) that accumulates new columns as it
moves through each stage. A few illustrative entry points:

```bash
# Prominence scoring over a CSV of video paths (writes per-object Appearance/Presence/Dynamics/Π)
python prominence_calculator.py videos.csv --output_csv prominence_output.csv

# Single-video rectified captioning demo (requires pretrained weights + config, see below)
python model_inference.py --video_number 1530 --video_dir ./dataset/MSRVTT/videos/all/ --no_of_frames 8

# Iterative, object-grounded evaluation of the refined captions
python metrics_calculation_iterative.py --input output_with_final_caption_iterative.csv --output-prefix metrics_iter

# Standard captioning metrics (BLEU/METEOR/ROUGE-L/CIDEr)
python video_caption_metrics.py --dataset your_captions.csv --output results.txt
```

Several of the batch/CSV-processing scripts (`ai_conversion.py`, `object_adder.py`,
`prominence_batch_creation*.py`, `filter_csv_data.py`) read/write hardcoded input/output filenames
at the bottom of the file (`if __name__ == "__main__":`) rather than exposing a CLI — edit those
paths to point at your own CSVs before running.

## Known gaps / reproducibility notes

This is a research codebase; the following were deliberately excluded or are known rough edges:

- **Legacy mPLUG-2 training/eval scripts excluded.** `caption_mplug.py`, `caption_mplug_scst.py`,
  `grounding_mplug.py`, `retrieval_img_mplug.py`, `retrieval_vid_mplug.py`, `videocap_mplug.py`,
  `videoqa_mplug.py`, `vqa_mplug.py`, and the `dataset/` dataloader package are unmodified
  [mPLUG-2](https://github.com/X-PLUG/mPLUG-2) upstream scaffolding for full model
  (re)training — not exercised by this paper, since the mPLUG backbone is used frozen. If you need
  to retrain mPLUG-2 from scratch, use the upstream repo directly.
- **`configs/*.yaml` and BERT config JSON are not included.** `model_inference.py`,
  `model_inference_prominence.py`, and `mPLUG_inference.py` load a YAML config (e.g.
  `./configs/caption_mplug_base.yaml`) and a `bert_config` JSON path referenced inside it — both
  originate from the upstream mPLUG-2 repo's config directory and were not part of this working
  folder. Source them from [X-PLUG/mPLUG-2](https://github.com/X-PLUG/mPLUG-2), or reconstruct a
  YAML exposing at minimum: `image_res`, `clip_name` (e.g. `"ViT-B-16"`), `text_encoder`,
  `text_decoder`, `bert_config` (path to a BERT config JSON), `vision_width`, `use_checkpoint`,
  `min_length`, `max_length`, `add_object`, `beam_size`.
- **`model_inference.py` / `model_inference_prominence.py` are single-video demo scripts**, not
  polished CLI tools — e.g. the key-frame image path used for caption generation is illustrative and
  may need adjusting per video, and the script exits before the final LLM caption-fusion call
  (uncomment the `conglomerate_sentences_v2` import/call to enable it end-to-end).
- **Object tracking helper (`object_tracker.py`) was not present** in the original working folder,
  so the scripts that depended on it (`object_builder.py`, `metric_calculation.py`,
  `metric_calculation2.py`) are excluded as superseded by the self-contained
  `object_prominence2.py` + `metrics_calculation_prominence.py` / `metrics_calculation_iterative.py`.
- Large intermediate CSV outputs and the human-evaluation survey website are not published in this
  repository; only the pipeline source code is included.

## Citation

If you use this code, please cite:

```bibtex
@article{dasadhikary2026procap,
  title   = {ProCap: Prominence-guided Object Rectification for Faithful Video Captioning},
  author  = {Das Adhikary, Debjyoti and Hazra, Aritra and Chakrabarti, Partha Pratim},
  journal = {Manuscript},
  year    = {2026}
}
```

This work builds on and extends the authors' prior papers:
- D. Das Adhikary, A. Hazra, P. P. Chakrabarti, "ReCap: Comprehensive video captioning via
  rectification and object-grounded frame summarization," *Asian Conference on Pattern Recognition*, 2025.
- D. Das Adhikary, A. Hazra, P. P. Chakrabarti, "ReFrame: rectification framework for image
  explaining architectures," *ACM IKDD CODS-COMAD*, 2024.

## Acknowledgements

Built on top of [mPLUG-2](https://github.com/X-PLUG/mPLUG-2) (Alibaba AliceMind) for the frozen
captioning backbone, [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) for object
detection/grounding, and [pycocoevalcap](https://github.com/salaniz/pycocoevalcap) for standard
captioning metrics.

## License

Released under the [MIT License](./LICENSE).
