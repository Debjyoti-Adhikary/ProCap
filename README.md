# ProCap: Prominence-guided Object Rectification for Faithful Video Captioning

Official code release for **"ProCap: Prominence-guided Object Rectification for Faithful Video
Captioning"** (Debjyoti Das Adhikary, Aritra Hazra, Partha Pratim Chakrabarti, IIT Kharagpur).

ProCap is a post-hoc, training-free video captioning pipeline: a frozen mPLUG captioning backbone
is rectified with YOLOv8-detected objects, objects are ranked by a **prominence score**
(Appearance × (Presence + Dynamics − Presence·Dynamics)), and an **iterative LLM refinement loop**
injects missing high-prominence objects into the caption over multiple rounds — without retraining
the underlying model.

![ProCap architecture](./Code_base/figures/architecture.png)

## Repository layout

- [`Code_base/`](./Code_base) — all pipeline source code (see below).
- [`Additional_Results/`](./Additional_Results) — supplementary results/figures.

## Setup

```bash
git clone https://github.com/Debjyoti-Adhikary/ProCap.git
cd ProCap/Code_base
pip install -r requirements.txt
```

`pycocoevalcap`'s METEOR scorer needs a local Java 1.8+ runtime. NLTK data auto-downloads on first run.

**Pretrained weights (not in this repo — too large for GitHub):**

| File | Target path | Source |
|---|---|---|
| mPLUG checkpoint | `Code_base/models/mplug_base.pth` | Trained per [mPLUG-2](https://github.com/X-PLUG/mPLUG-2)'s protocol; reused unchanged from our prior [ReCap](https://doi.org/10.1007/978-981-96-0966-6_23) work |
| CLIP ViT-B/16 backbone | `Code_base/models/ViT-B-16.tar`, `Code_base/models/clip/ViT-B-16.tar` | See [mPLUG-2](https://github.com/X-PLUG/mPLUG-2) for the converted checkpoint |
| Word2vec vectors | `Code_base/models/GoogleNews-vectors-negative300.bin` | [Google word2vec](https://code.google.com/archive/p/word2vec/) — a real runtime dependency of `models/reframe_predictor_appearance.py` |
| YOLOv8 weights | `yolov8s.pt` / `yolov8n.pt` | Auto-downloaded by `ultralytics` |

**API keys** (LLM caption fusion / refinement stages only — read from env, nothing hardcoded):

```bash
export OPENAI_API_KEY="..."
export TOGETHER_API_KEY="..."   # optional
```

**Datasets:** evaluated on [MSR-VTT](https://www.microsoft.com/en-us/research/publication/msr-vtt-a-large-video-description-dataset-for-bridging-video-and-language/)
and [MSVD](https://www.cs.utexas.edu/users/ml/clamp/videoDescription/); download separately.

## Usage

```bash
# Prominence scoring over a CSV of video paths
python prominence_calculator.py videos.csv --output_csv prominence_output.csv

# Single-video rectified captioning demo
python model_inference.py --video_number 1530 --video_dir ./dataset/MSRVTT/videos/all/ --no_of_frames 8

# Object-grounded evaluation of iteratively refined captions
python metrics_calculation_iterative.py --input captions_iterative.csv --output-prefix metrics_iter

# Standard captioning metrics (BLEU/METEOR/ROUGE-L/CIDEr)
python video_caption_metrics.py --dataset your_captions.csv --output results.txt
```

Batch/CSV-processing scripts (`ai_conversion.py`, `object_adder.py`, `prominence_batch_creation*.py`,
`filter_csv_data.py`) read/write hardcoded I/O filenames at the bottom of the file rather than
exposing a CLI — edit those paths before running.

## Known gaps

- **Legacy mPLUG-2 training scripts are excluded** (unmodified upstream scaffolding for full model
  retraining, not exercised by this paper since the backbone is used frozen). See
  [X-PLUG/mPLUG-2](https://github.com/X-PLUG/mPLUG-2) if you need to retrain it.
- **`configs/*.yaml` + BERT config JSON are not included.** `model_inference.py`,
  `model_inference_prominence.py`, and `mPLUG_inference.py` need a YAML config exposing at least
  `image_res`, `clip_name`, `text_encoder`, `text_decoder`, `bert_config`, `vision_width`,
  `use_checkpoint`, `min_length`, `max_length`, `add_object`, `beam_size` — source from
  [X-PLUG/mPLUG-2](https://github.com/X-PLUG/mPLUG-2).
- `model_inference.py` / `model_inference_prominence.py` are illustrative single-video demos, not
  polished CLI tools (e.g. they exit before the final LLM fusion call by default).

## Citation

```bibtex
@article{dasadhikary2026procap,
  title   = {ProCap: Prominence-guided Object Rectification for Faithful Video Captioning},
  author  = {Das Adhikary, Debjyoti and Hazra, Aritra and Chakrabarti, Partha Pratim},
  journal = {Manuscript},
  year    = {2026}
}
```

Builds on the authors' prior work: [ReCap](https://doi.org/10.1007/978-981-96-0966-6_23) (ACPR 2025)
and [ReFrame](https://dl.acm.org/doi/10.1145/3627217.3627226) (ACM CODS-COMAD 2024).

## Acknowledgements

Built on [mPLUG-2](https://github.com/X-PLUG/mPLUG-2) for the captioning backbone,
[Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) for detection, and
[pycocoevalcap](https://github.com/salaniz/pycocoevalcap) for metrics.

## License

[MIT](./LICENSE)
