import cv2
import numpy as np
from ultralytics import YOLO
from collections import defaultdict
from typing import Dict, List, Optional
import uuid
import argparse
import os
import json


# ══════════════════════════════════════════════════════════════════════════════
# KEY-FRAME EXTRACTION  (v4 — Hamming distance + time-gap, from attached script)
# ══════════════════════════════════════════════════════════════════════════════

def _compute_hamming_distance(frame1: np.ndarray, frame2: np.ndarray) -> float:
    """
    Average ORB-descriptor Hamming distance between two grayscale frames.
    Returns 0 when either frame yields no keypoints.
    """
    orb = cv2.ORB_create()
    kp1, des1 = orb.detectAndCompute(frame1, None)
    kp2, des2 = orb.detectAndCompute(frame2, None)

    if des1 is None or des2 is None:
        return 0.0

    bf      = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(des1, des2)
    dists   = [m.distance for m in matches]
    return float(np.mean(dists)) if dists else 0.0


def extract_key_frames_v4(
    video_path: str,
    output_dir: Optional[str] = None,
    save_img: bool = False,
    threshold: float = 30.0,
    max_frames: int = 8,
) -> List[int]:
    """
    Extract up to *max_frames* key frames from *video_path*.

    A frame is selected when **either** condition holds:
      • ORB Hamming distance to the previous key frame exceeds *threshold*
      • Elapsed time since the last key frame ≥ (total_duration / max_frames)

    Parameters
    ----------
    video_path : str   Input video path.
    output_dir : str or None
                 If given, raw (unannotated) key frames are saved here as JPEG.
    save_img   : bool  Whether to write the raw images to *output_dir*.
    threshold  : float Hamming-distance threshold (default 30).
    max_frames : int   Hard cap on extracted frames (default 8).

    Returns
    -------
    List[int]  Frame indices of selected key frames.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps          = cap.get(cv2.CAP_PROP_FPS)
    duration     = total_frames / fps if fps > 0 else float(total_frames)
    min_time_gap = duration / max_frames

    if output_dir and save_img:
        os.makedirs(output_dir, exist_ok=True)

    key_frames = []   # type: List[int]
    frame_index       = 0
    prev_gray         = None
    last_kf_time      = -min_time_gap   # allow first frame to be selected

    while frame_index < total_frames and len(key_frames) < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        gray         = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        current_time = frame_index / fps if fps > 0 else float(frame_index)

        time_gap_exceeded   = (current_time - last_kf_time) >= min_time_gap
        hamming_exceeded    = False

        if prev_gray is not None:
            hamming_exceeded = _compute_hamming_distance(prev_gray, gray) > threshold

        if hamming_exceeded or time_gap_exceeded:
            key_frames.append(frame_index)
            last_kf_time = current_time
            if output_dir and save_img:
                cv2.imwrite(os.path.join(output_dir, f"key_frame_{frame_index}.jpg"),
                            frame)

        prev_gray   = gray
        frame_index += 1

    cap.release()
    return key_frames


def save_annotated_keyframes(
    video_path: str,
    detector,
    output_dir: str,
    prominence_scores: Optional[List[dict]] = None,
    max_frames: int = 8,
    threshold: float = 30.0,
) -> List[str]:
    """
    Extract key frames with the v4 approach, run YOLO on each, draw per-instance
    bounding boxes, and save annotated images to *output_dir*.

    Each detection in a key frame is matched to the correct tracked instance by
    finding the nearest last-known centroid of the same class.  This ensures
    the displayed prominence score belongs to that specific instance, not the
    class as a whole.

    Parameters
    ----------
    video_path        : str             Input video.
    detector          : YOLO            Loaded YOLOv8 model.
    output_dir        : str             Folder for annotated JPEG output.
    prominence_scores : List[dict] or None
                        Output of ObjectProminence.compute_prominence().
                        Must contain 'cls_id', 'last_centroid', 'object_id',
                        and 'prominence' keys for per-instance matching.
    max_frames        : int             Key frames to extract (default 8).
    threshold         : float           Hamming threshold for v4 (default 30).

    Returns
    -------
    List[str]  Paths to every saved annotated image.
    """
    os.makedirs(output_dir, exist_ok=True)

    # ── build per-class lookup: cls_id → list of instance entries ────────────
    # Each entry keeps the last centroid so we can match new detections to the
    # correct tracked instance rather than just the best score per class.
    cls_instances = defaultdict(list)  # type: Dict[int, List[dict]]
    if prominence_scores:
        for entry in prominence_scores:
            cid = entry.get('cls_id')
            lc  = entry.get('last_centroid')
            if cid is not None and lc is not None:
                cls_instances[cid].append(entry)

    def _match_instance(cls_id, centroid):
        """Return (obj_id, inst_num, prominence) for the nearest tracked instance."""
        candidates = cls_instances.get(cls_id, [])
        if not candidates:
            return None, 1, None
        best = min(
            candidates,
            key=lambda e: float(np.linalg.norm(
                np.array(centroid) - np.array(e['last_centroid'])
            ))
        )
        # parse instance number from obj_id  "<cls>_NNN_<hex>"
        parts = best['object_id'].split('_')
        try:
            inst_num = int(parts[1])
        except (IndexError, ValueError):
            inst_num = 1
        return best['object_id'], inst_num, best['prominence']

    # ── get key frame indices ─────────────────────────────────────────────────
    print(f"\n  Extracting up to {max_frames} key frames (v4 / Hamming + time-gap) …")
    kf_indices = extract_key_frames_v4(
        video_path, threshold=threshold, max_frames=max_frames
    )
    print(f"  → {len(kf_indices)} key frames selected: {kf_indices}")

    cap         = cv2.VideoCapture(video_path)
    saved_paths = []  # type: List[str]

    for rank, fidx in enumerate(kf_indices, start=1):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ret, frame = cap.read()
        if not ret:
            print(f"  [WARN] Could not read frame {fidx}, skipping.")
            continue

        results    = detector(frame, verbose=False)[0]
        detections = []
        inline_prom = {}  # type: Dict[str, float]

        for i, box in enumerate(results.boxes.xyxy.cpu().numpy()):
            cls_id   = int(results.boxes.cls[i].item())
            x1,y1,x2,y2 = box
            centroid = ((x1 + x2) / 2, (y1 + y2) / 2)

            # match to the closest tracked instance of this class
            obj_id, inst_num, score = _match_instance(cls_id, centroid)

            # if no tracked instance exists (object appeared late / not tracked),
            # create a temporary display id so the box still renders
            if obj_id is None:
                obj_id = f"{cls_id}_{i + 1:03d}_tmp"

            detections.append((obj_id, tuple(box), cls_id))
            if score is not None:
                inline_prom[obj_id] = score

        annotated = _draw_boxes(frame, detections, inline_prom, results.names)

        # watermark
        h, w = annotated.shape[:2]
        cv2.putText(annotated,
                    f"key frame {rank}/{len(kf_indices)}  (#{fidx})",
                    (10, h - 10), cv2.FONT_HERSHEY_DUPLEX,
                    0.5, (200, 200, 200), 1, cv2.LINE_AA)

        out_path = os.path.join(output_dir, f"kf_{rank:02d}_frame{fidx}.jpg")
        cv2.imwrite(out_path, annotated)
        saved_paths.append(out_path)
        print(f"  Saved key frame {rank:>2}/{len(kf_indices)}: {out_path}"
              f"  ({len(detections)} detection{'s' if len(detections)!=1 else ''})")

    cap.release()
    return saved_paths


# ── Colour palette — 16 visually distinct colours, one per *instance* ─────────
_PALETTE = [
    ( 56, 182, 255), (255,  56,  56), ( 56, 255, 130), (255, 182,  56),
    (182,  56, 255), ( 56, 255, 255), (255,  56, 182), (130, 255,  56),
    (255, 130,  56), ( 56, 130, 255), (255, 255,  56), (182, 255,  56),
    ( 56,  56, 255), (255,  56, 130), ( 56, 255,  56), (130,  56, 255),
]

def instance_color(inst_num: int) -> tuple:
    """Return a unique colour for each instance number, cycling the palette."""
    return _PALETTE[(inst_num - 1) % len(_PALETTE)]


# ── ObjectProminence ───────────────────────────────────────────────────────────
class ObjectProminence:
    """
    Tracks every *distinct* object instance across frames and computes a
    per-instance prominence score (appearance × persistence + dynamics).

    Tracking strategy
    -----------------
    All detections in a frame are assigned IDs in one batch pass rather than
    one-at-a-time.  For each class we build a full distance matrix between
    currently active tracks and new detections, then greedily assign the
    globally minimum-cost pair, repeating until no valid pair remains.  This
    guarantees that two objects of the same class that are close to each other
    are never incorrectly merged into one track.

    Stale tracks (not matched for more than *max_age* frames) are retired so
    that a re-appearing object is treated as a new instance instead of
    incorrectly inheriting an old track.
    """

    def __init__(self, detector, match_threshold: int = 80, max_age: int = 30):
        """
        Parameters
        ----------
        detector        : YOLO   Loaded YOLOv8 model.
        match_threshold : int    Maximum centroid-distance (pixels) allowed for
                                 a detection→track match.  Increase for fast-
                                 moving objects or low-FPS videos.
        max_age         : int    Frames a track can go unmatched before it is
                                 retired.  Prevents ghost re-associations.
        """
        self.detector        = detector
        self.match_threshold = match_threshold
        self.max_age         = max_age

        # per-instance accumulated data
        self.object_data = defaultdict(lambda: {
            'appearances': [],
            'presence':    0,
            'centroids':   [],
            'dynamics':    [],
            'first_seen':  None,
            'last_seen':   None,
            'class_label': None,
            'cls_id':      None,   # integer class id — needed for keyframe matching
        })

        # active tracks:  obj_id → {'centroid': (cx,cy), 'last_frame': int}
        self._active = {}   # type: Dict[str, dict]

        # instance counter per class label, used for readable display names
        self._instance_counter = defaultdict(int)  # cls_str → count

    # ── helpers ──────────────────────────────────────────────────────────────
    @staticmethod
    def compute_centroid(box):
        x1, y1, x2, y2 = box
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    @staticmethod
    def compute_distance(c1, c2):
        return float(np.linalg.norm(np.array(c1) - np.array(c2)))

    def format_time(self, frame_index, fps):
        if fps <= 0:
            return "00:00"
        seconds = int(frame_index / fps)
        return f"{seconds // 60:02d}:{seconds % 60:02d}"

    # ── per-frame batch ID assignment ─────────────────────────────────────────
    def assign_ids_for_frame(self, detections, frame_index):
        """
        Assign a stable obj_id to every detection in the current frame.

        Parameters
        ----------
        detections  : list of (cls_str, centroid)   All detections this frame.
        frame_index : int

        Returns
        -------
        list of str  obj_ids in the same order as *detections*.
        """
        # retire stale tracks first
        stale = [oid for oid, t in self._active.items()
                 if (frame_index - t['last_frame']) > self.max_age]
        for oid in stale:
            del self._active[oid]

        assigned = [None] * len(detections)

        # group detection indices by class so matching stays within-class
        cls_to_det_indices = defaultdict(list)
        for i, (cls_str, _) in enumerate(detections):
            cls_to_det_indices[cls_str].append(i)

        for cls_str, det_indices in cls_to_det_indices.items():
            # active tracks that belong to this class
            track_ids = [oid for oid in self._active if oid.startswith(cls_str + '_')]

            det_centroids   = [detections[i][1] for i in det_indices]
            track_centroids = [self._active[oid]['centroid'] for oid in track_ids]

            # build full distance matrix  (tracks × detections)
            used_tracks = set()
            used_dets   = set()

            if track_ids and det_centroids:
                dist_matrix = np.array([
                    [self.compute_distance(tc, dc)
                     for dc in det_centroids]
                    for tc in track_centroids
                ], dtype=float)

                # greedy one-to-one assignment: repeatedly pick the global minimum
                while True:
                    # mask already-used rows/cols with infinity
                    if used_tracks:
                        dist_matrix[list(used_tracks), :] = np.inf
                    if used_dets:
                        dist_matrix[:, list(used_dets)] = np.inf

                    min_val = dist_matrix.min()
                    if min_val > self.match_threshold or np.isinf(min_val):
                        break

                    t_idx, d_idx = np.unravel_index(dist_matrix.argmin(),
                                                    dist_matrix.shape)
                    matched_oid = track_ids[t_idx]
                    global_det_idx = det_indices[d_idx]

                    assigned[global_det_idx] = matched_oid
                    self._active[matched_oid]['centroid']   = det_centroids[d_idx]
                    self._active[matched_oid]['last_frame'] = frame_index

                    used_tracks.add(t_idx)
                    used_dets.add(d_idx)

            # unmatched detections → spawn new tracks
            for local_d, global_d in enumerate(det_indices):
                if assigned[global_d] is None:
                    self._instance_counter[cls_str] += 1
                    inst_num = self._instance_counter[cls_str]
                    new_id   = f"{cls_str}_{inst_num:03d}_{uuid.uuid4().hex[:4]}"
                    assigned[global_d] = new_id
                    self._active[new_id] = {
                        'centroid':   detections[global_d][1],
                        'last_frame': frame_index,
                    }

        return assigned

    # ── main processing loop ─────────────────────────────────────────────────
    def process_video(self, video_path, output_path=None, show_prominence=True):
        """
        Process *video_path*, draw bounding boxes on every frame, write the
        annotated video to *output_path*, and return per-instance prominence
        scores.

        Parameters
        ----------
        video_path     : str         Input video.
        output_path    : str or None Annotated output video path.
        show_prominence: bool        Overlay live per-instance prominence score.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps          = cap.get(cv2.CAP_PROP_FPS)
        frame_area   = frame_width * frame_height
        d_max        = np.sqrt(frame_width**2 + frame_height**2)

        if output_path is None:
            stem, _ = os.path.splitext(os.path.basename(video_path))
            output_path = os.path.join(os.path.dirname(video_path) or ".",
                                       f"{stem}_annotated.mp4")

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, fps,
                                 (frame_width, frame_height))

        running_prominence = {}  # type: Dict[str, float]

        frame_index = 0
        print(f"\n{'─'*60}")
        print(f"  Input  : {video_path}")
        print(f"  Output : {output_path}")
        print(f"  Frames : {total_frames}  |  FPS : {fps:.2f}")
        print(f"{'─'*60}\n")

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            results    = self.detector(frame, verbose=False)[0]
            boxes_np   = results.boxes.xyxy.cpu().numpy()
            cls_ids_np = results.boxes.cls.cpu().numpy().astype(int)

            # ── build detection list and assign IDs in one batch ──────────────
            raw_detections = []   # (cls_str, centroid) — for ID assignment
            box_list       = []   # (x1,y1,x2,y2) — for drawing & scoring

            for i, box in enumerate(boxes_np):
                x1, y1, x2, y2 = box
                centroid = self.compute_centroid((x1, y1, x2, y2))
                raw_detections.append((str(cls_ids_np[i]), centroid))
                box_list.append((x1, y1, x2, y2))

            obj_ids = self.assign_ids_for_frame(raw_detections, frame_index)

            objects_in_frame = {}  # type: Dict[str, tuple]
            frame_detections = []  # (obj_id, box, cls_id) — for _draw_boxes

            for i, obj_id in enumerate(obj_ids):
                cls_id   = cls_ids_np[i]
                x1,y1,x2,y2 = box_list[i]
                centroid = raw_detections[i][1]

                obj_area         = (x2 - x1) * (y2 - y1)
                appearance_score = obj_area / frame_area

                data = self.object_data[obj_id]
                data['appearances'].append(appearance_score)
                data['presence']    += 1
                data['class_label']  = results.names[cls_id]
                data['cls_id']       = cls_id
                if data['first_seen'] is None:
                    data['first_seen'] = frame_index
                data['last_seen'] = frame_index
                data['centroids'].append((frame_index, centroid))

                objects_in_frame[obj_id] = centroid
                frame_detections.append((obj_id, (x1, y1, x2, y2), cls_id))

            # ── dynamics (inter-object distances) ────────────────────────────
            for obj_id, centroid in objects_in_frame.items():
                others = [oc for oid, oc in objects_in_frame.items()
                          if oid != obj_id]
                dyn = (sum(self.compute_distance(centroid, oc) for oc in others)
                       / (len(others) * d_max)) if others else 0.0
                self.object_data[obj_id]['dynamics'].append(dyn)

            # ── update running per-instance prominence ────────────────────────
            elapsed = frame_index + 1
            for obj_id, data in self.object_data.items():
                A = np.mean(data['appearances']) if data['appearances'] else 0
                P = data['presence'] / elapsed
                D = np.mean(data['dynamics']) / elapsed if data['dynamics'] else 0
                running_prominence[obj_id] = A * (P + D - P * D)

            # ── draw annotated frame ──────────────────────────────────────────
            annotated = _draw_boxes(frame, frame_detections,
                                    running_prominence if show_prominence else {},
                                    results.names)
            writer.write(annotated)
            frame_index += 1

            if frame_index % 30 == 0 or frame_index == total_frames:
                pct = (frame_index / total_frames * 100) if total_frames > 0 else 0
                print(f"\r  Processing … {frame_index}/{total_frames} "
                      f"frames ({pct:.1f} %)", end="", flush=True)

        cap.release()
        writer.release()
        print("\n")

        if total_frames <= 0 and frame_index > 0:
            total_frames = frame_index

        scores = self.compute_prominence(total_frames, fps)
        return scores, output_path

    # ── per-instance prominence scores ───────────────────────────────────────
    def compute_prominence(self, total_frames, fps):
        prominence_scores = []
        for obj_id, data in self.object_data.items():
            A = np.mean(data['appearances']) if data['appearances'] else 0
            P = data['presence'] / total_frames if total_frames > 0 else 0
            D = (np.mean(data['dynamics']) / total_frames
                 if (data['dynamics'] and total_frames > 0) else 0)

            prominence = A * (P + D - P * D)
            # last known centroid — used by keyframe matching to re-identify instance
            # cast to plain Python floats so the dict is JSON-serialisable
            raw_lc = data['centroids'][-1][1] if data['centroids'] else None
            last_centroid = (float(raw_lc[0]), float(raw_lc[1])) if raw_lc else None
            prominence_scores.append({
                'object_id':    obj_id,
                'class_label':  data['class_label'],
                'cls_id':       int(data['cls_id']) if data['cls_id'] is not None else None,
                'appearance':   round(float(A), 4),
                'persistence':  round(float(P), 4),
                'dynamics':     round(float(D), 4),
                'prominence':   round(float(prominence), 4),
                'start_time':   self.format_time(data['first_seen'], fps),
                'end_time':     self.format_time(data['last_seen'],  fps),
                'last_centroid': last_centroid,
            })

        return sorted(prominence_scores,
                      key=lambda x: x['prominence'], reverse=True)


# ── Drawing helper ─────────────────────────────────────────────────────────────
def _draw_boxes(frame, detections, prominence_map, class_names):
    """
    Draw annotated bounding boxes on *frame* (returns a copy).

    Each distinct instance gets a unique colour derived from its instance
    number so objects of the same class are still visually separable.
    Label format:  <class> #<N>  p=<score>
    """
    out = frame.copy()
    for obj_id, (x1, y1, x2, y2), cls_id in detections:
        # ── parse instance number from obj_id  "<cls>_<NNN>_<hex>" ───────────
        parts = obj_id.split('_')
        try:
            inst_num = int(parts[1])
        except (IndexError, ValueError):
            inst_num = 1

        color = instance_color(inst_num)          # unique per instance
        pt1   = (int(x1), int(y1))
        pt2   = (int(x2), int(y2))
        label = class_names[cls_id]
        score = prominence_map.get(obj_id)
        tag   = (f"{label} #{inst_num}  p={score:.3f}"
                 if score is not None else f"{label} #{inst_num}")

        # bounding box
        cv2.rectangle(out, pt1, pt2, color, 2)

        # filled label background
        font       = cv2.FONT_HERSHEY_DUPLEX
        font_scale = 0.55
        thickness  = 1
        (tw, th), baseline = cv2.getTextSize(tag, font, font_scale, thickness)
        tag_pt1 = (pt1[0], max(pt1[1] - th - baseline - 6, 0))
        tag_pt2 = (pt1[0] + tw + 6, max(pt1[1], th + baseline + 6))
        cv2.rectangle(out, tag_pt1, tag_pt2, color, cv2.FILLED)

        brightness = 0.299*color[2] + 0.587*color[1] + 0.114*color[0]
        txt_color  = (20, 20, 20) if brightness > 160 else (245, 245, 245)
        cv2.putText(out, tag,
                    (pt1[0] + 3, max(pt1[1] - baseline - 2, th)),
                    font, font_scale, txt_color, thickness, cv2.LINE_AA)

    return out


# ── CLI entry-point ────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="YOLOv8 object detection with prominence scoring")
    parser.add_argument("video",
                        help="Path to the input video file")
    parser.add_argument("--output", "-o", default=None,
                        help="Path for the annotated output video "
                             "(default: <input>_annotated.mp4)")
    parser.add_argument("--model", "-m", default="yolov8n.pt",
                        help="YOLOv8 model weights  (default: yolov8n.pt)")
    parser.add_argument("--no-score", action="store_true",
                        help="Hide live prominence score on boxes")
    parser.add_argument("--match-threshold", type=int, default=80, metavar="PX",
                        help="Max centroid distance (px) to re-identify an "
                             "existing track.  Raise for fast/distant objects "
                             "(default: 80)")
    parser.add_argument("--max-age", type=int, default=30, metavar="FRAMES",
                        help="Frames a track survives without a match before "
                             "being retired  (default: 30)")
    parser.add_argument("--json", "-j", default=None,
                        help="Optional path to save prominence scores as JSON")
    parser.add_argument("--top", "-t", type=int, default=10,
                        help="Number of top objects to print  (default: 10)")
    # ── key-frame snapshot flags ──────────────────────────────────────────────
    parser.add_argument("--keyframes", "-k", nargs="?", const="snapshots",
                        default=None, metavar="BASE_DIR",
                        help="Save annotated key-frame snapshots using the v4 "
                             "extraction approach.  Images are written to "
                             "BASE_DIR/<video_id>/  (default BASE_DIR: snapshots). "
                             "Pass the flag with no argument to use the default, "
                             "or supply a custom base directory.")
    parser.add_argument("--kf-count", type=int, default=8, metavar="N",
                        help="Number of key frames to extract  (default: 8)")
    parser.add_argument("--kf-threshold", type=float, default=30.0, metavar="T",
                        help="ORB Hamming-distance threshold for v4 key-frame "
                             "selection  (default: 30.0; lower → more sensitive)")
    args = parser.parse_args()

    if not os.path.isfile(args.video):
        raise SystemExit(f"[ERROR] Video not found: {args.video}")

    # derive a clean video_id from the filename (no extension, no spaces)
    video_id = os.path.splitext(os.path.basename(args.video))[0]
    video_id = video_id.replace(" ", "_")

    print(f"\nLoading model: {args.model}")
    model = YOLO(args.model)

    # ── step 1: full-video pass (bounding boxes + prominence scores) ──────────
    analyser = ObjectProminence(model,
                                match_threshold=args.match_threshold,
                                max_age=args.max_age)
    scores, out_path = analyser.process_video(
        video_path=args.video,
        output_path=args.output,
        show_prominence=not args.no_score,
    )

    # ── print results table ───────────────────────────────────────────────────
    top_n = scores[:args.top]
    col = "{:<30} {:<12} {:<12} {:<12} {:<12} {:<10} {:<10}"
    header = col.format(
        "Object ID", "Class", "Appearance", "Persistence",
        "Dynamics", "Prominence", "Time span")
    print(f"\n{'═'*len(header)}")
    print("  TOP PROMINENCE SCORES")
    print(f"{'═'*len(header)}")
    print(f"  {header}")
    print(f"  {'─'*len(header)}")
    for s in top_n:
        print("  " + col.format(
            s['object_id'][:28],
            s['class_label'],
            s['appearance'],
            s['persistence'],
            s['dynamics'],
            s['prominence'],
            f"{s['start_time']} → {s['end_time']}",
        ))
    print(f"{'═'*len(header)}\n")
    print(f"  Annotated video  : {out_path}")

    # ── optionally save JSON ──────────────────────────────────────────────────
    if args.json:
        with open(args.json, "w") as f:
            json.dump(scores, f, indent=2)
        print(f"  Prominence JSON  : {args.json}")

    # ── step 2 (optional): key-frame snapshots ────────────────────────────────
    if args.keyframes is not None:
        # always nest under  <base_dir>/<video_id>/
        kf_dir = os.path.join(args.keyframes, video_id)
        saved = save_annotated_keyframes(
            video_path=args.video,
            detector=model,
            output_dir=kf_dir,
            prominence_scores=scores,
            max_frames=args.kf_count,
            threshold=args.kf_threshold,
        )
        print(f"\n  Key-frame snapshots ({len(saved)}) saved to: {kf_dir}/")
        for p in saved:
            print(f"    {os.path.basename(p)}")

    print()


if __name__ == "__main__":
    main()