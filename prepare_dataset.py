import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')
import cv2
import dlib
import numpy as np
import json
import pandas as pd
from tqdm import tqdm
import logging
import configparser
import random
import re
from pathlib import Path
from collections import defaultdict
from functools import lru_cache

SHOW_PROGRESS = False

_console_handler = logging.StreamHandler()
_console_handler.setLevel(logging.ERROR)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("processing_samm.log"),
        _console_handler
    ]
)
logging.captureWarnings(True)
logger = logging.getLogger(__name__)

def load_config():
    config = configparser.ConfigParser()
    config_path = 'config.ini'

    if not os.path.exists(config_path):
        config['PATHS'] = {
            'raw_data_dir': "",
            'sequences_dir': "",
            'optical_flow_dir': "",
            'landmarks_dir': "",
            'coding_excel': "",
            'face_cascade': "",
            'shape_predictor': "",
            'splits_dir': ""
        }
        config['PARAMETERS'] = {
            'image_size': '128',
            'sequence_length': '32',
            'min_sequences_per_class': '475',
            'random_seed': '42'
        }
        config['CLASSES'] = {
            'excluded_classes': '',
            'valid_classes': ''
        }

        with open(config_path, 'w') as f:
            config.write(f)
        logger.info(f"Created default config file: {config_path}")

    config.read(config_path)
    return config

config = load_config()

raw_data_dir = config['PATHS']['raw_data_dir']
sequences_dir = config['PATHS']['sequences_dir']
optical_flow_dir = config['PATHS']['optical_flow_dir']
landmarks_dir = config['PATHS']['landmarks_dir']
coding_excel = config['PATHS']['coding_excel']
face_cascade_path = config['PATHS']['face_cascade']
shape_predictor_path = config['PATHS']['shape_predictor']
splits_dir = config['PATHS'].get('splits_dir', 'splits')
IMAGE_SIZE = int(config['PARAMETERS']['image_size'])
SEQUENCE_LENGTH = int(config['PARAMETERS']['sequence_length'])
MIN_SEQUENCES = int(config['PARAMETERS']['min_sequences_per_class'])
RANDOM_SEED = int(config['PARAMETERS'].get('random_seed', '42'))
CROP_MARGIN = 0.2

def makedir(path):
    path = Path(path)
    if not path.exists():
        path.mkdir(parents=True, exist_ok=True)
        logger.info(f"Created directory: {path}")

def get_frame_num(filename):
    nums = re.findall(r'\d+', filename)
    return int(nums[-1]) if nums else 0

def initialize_detectors():
    try:
        if not os.path.exists(shape_predictor_path):
            raise FileNotFoundError(f"Landmark predictor file not found: {shape_predictor_path}")
        if not os.path.exists(face_cascade_path):
            raise FileNotFoundError(f"Cascade classifier file not found: {face_cascade_path}")

        predictor = dlib.shape_predictor(shape_predictor_path)
        detector = dlib.get_frontal_face_detector()
        face_cascade = cv2.CascadeClassifier(face_cascade_path)
        logger.info("Face detector and landmark predictor initialized")
        return predictor, detector, face_cascade
    except Exception as e:
        logger.error(f"Failed to initialize detectors: {str(e)}")
        raise

try:
    predictor, detector, face_cascade = initialize_detectors()
except Exception as e:
    logger.critical(f"Detector loading failed, aborting: {str(e)}")
    exit(1)

def analyze_class_distribution():
    logger.info("Analyzing class distribution...")
    df = pd.read_excel(coding_excel)

    emotion_counts = {}
    sequence_info = defaultdict(list)
    valid_sequences = 0
    invalid_sequences = 0

    for _, row in df.iterrows():
        emotion = str(row['Estimated Emotion']).strip().lower()
        if emotion in ['', 'nan', 'none']:
            invalid_sequences += 1
            continue

        try:
            subject = str(int(float(row['Subject']))).zfill(3)
            filename = str(row['Filename']).strip()

            onset_value = str(row['Onset Frame']).strip()
            apex_value = str(row['Apex Frame']).strip()
            offset_value = str(row['Offset Frame']).strip()

            if any(val in ['/', '', 'NaN', 'nan', None] for val in [onset_value, apex_value, offset_value]):
                invalid_sequences += 1
                continue

            onset = int(float(onset_value)) - 1
            apex = int(float(apex_value)) - 1
            offset = int(float(offset_value)) - 1

            if onset < 0 or apex < 0 or offset < 0 or not (onset <= apex <= offset):
                invalid_sequences += 1
                continue

        except (ValueError, TypeError):
            invalid_sequences += 1
            continue

        if emotion not in emotion_counts:
            emotion_counts[emotion] = 0
        emotion_counts[emotion] += 1

        sequence_info[emotion].append({
            'subject': subject,
            'filename': filename,
            'onset': onset,
            'apex': apex,
            'offset': offset
        })
        valid_sequences += 1

    sorted_emotions = sorted(emotion_counts.items(), key=lambda x: x[1])
    logger.info(f"Valid sequences: {valid_sequences}, invalid/skipped: {invalid_sequences}")

    for emotion, count in sorted_emotions:
        logger.info(f"{emotion}: {count} sequences")

    excluded_classes = [emotion for emotion, _ in sorted_emotions[:3]]
    valid_classes = [emotion for emotion, _ in sorted_emotions[3:]]

    logger.info(f"Excluded classes: {excluded_classes}")
    logger.info(f"Retained classes: {valid_classes}")

    config['CLASSES']['excluded_classes'] = ','.join(excluded_classes)
    config['CLASSES']['valid_classes'] = ','.join(valid_classes)
    with open('config.ini', 'w') as f:
        config.write(f)

    return valid_classes, sequence_info

def detect_largest_face(gray):
    faces = detector(gray)
    if len(faces) == 0:
        return None
    return max(faces, key=lambda r: r.width() * r.height())

@lru_cache(maxsize=None)
def get_crop_box(sequence_path):
    names = sorted([f for f in os.listdir(sequence_path) if f.lower().endswith('.jpg')], key=get_frame_num)
    if not names:
        return None

    probe = sorted(set(np.linspace(0, len(names) - 1, num=min(5, len(names))).astype(int).tolist()))
    for idx in probe:
        gray = cv2.imread(os.path.join(sequence_path, names[idx]), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        face = detect_largest_face(gray)
        if face is None:
            continue

        h, w = gray.shape
        cx = (face.left() + face.right()) / 2.0
        cy = (face.top() + face.bottom()) / 2.0
        side = max(face.width(), face.height()) * (1.0 + 2.0 * CROP_MARGIN)
        side = int(round(min(side, h, w)))
        x0 = int(round(min(max(cx - side / 2.0, 0), w - side)))
        y0 = int(round(min(max(cy - side / 2.0, 0), h - side)))
        return x0, y0, side

    logger.warning(f"No face detected in the probed frames of {sequence_path}")
    return None

def load_cropped_gray(img_path, box):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    x0, y0, side = box
    crop = img[y0:y0 + side, x0:x0 + side]
    return cv2.resize(crop, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)

def extract_face_landmarks(img_path, box):
    try:
        gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            return None
        face = detect_largest_face(gray)
        if face is None:
            return None
        shape = predictor(gray, face)
        x0, y0, side = box
        scale = IMAGE_SIZE / float(side)
        return [((shape.part(i).x - x0) * scale, (shape.part(i).y - y0) * scale) for i in range(68)]
    except Exception:
        return None

def fill_missing_landmarks(landmarks_list):
    filled = list(landmarks_list)
    last = None
    for i in range(len(filled)):
        if filled[i] is not None:
            last = filled[i]
        elif last is not None:
            filled[i] = last
    nxt = None
    for i in range(len(filled) - 1, -1, -1):
        if filled[i] is not None:
            nxt = filled[i]
        elif nxt is not None:
            filled[i] = nxt
    return filled

def extract_optical_flow_crop(prev_img_path, next_img_path, box):
    try:
        prev_img = load_cropped_gray(prev_img_path, box)
        next_img = load_cropped_gray(next_img_path, box)
        if prev_img is None or next_img is None:
            return None
        return cv2.calcOpticalFlowFarneback(prev_img, next_img, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    except Exception as e:
        logger.error(f"Optical flow extraction failed: {str(e)}")
        return None

def preprocess_image(img_path, box):
    img = load_cropped_gray(img_path, box)
    if img is None:
        return None
    return img.astype(np.float32) / 255.0

def preprocess_all_images():
    logger.info("Preprocessing all raw images...")
    df = pd.read_excel(coding_excel)
    valid_classes = config['CLASSES']['valid_classes'].split(',')

    for _, row in tqdm(df.iterrows(), total=df.shape[0], desc="Preprocessing raw images", disable=not SHOW_PROGRESS):
        emotion = str(row['Estimated Emotion']).strip().lower()
        if emotion not in valid_classes:
            continue
        try:
            subject = str(int(float(row['Subject']))).zfill(3)
        except Exception:
            continue

        filename = str(row['Filename']).strip()
        sequence_path = os.path.join(raw_data_dir, f"{subject}", filename)
        if not os.path.exists(sequence_path):
            continue

        box = get_crop_box(sequence_path)
        if box is None:
            logger.warning(f"{sequence_path}: no face found, sequence skipped")
            continue

        subject_landmarks_dir = os.path.join(landmarks_dir, f"{subject}", filename)
        subject_optical_flow_dir = os.path.join(optical_flow_dir, f"{subject}", filename)
        makedir(subject_landmarks_dir)
        makedir(subject_optical_flow_dir)

        raw_frames = [f for f in os.listdir(sequence_path) if f.lower().endswith('.jpg')]
        frames = sorted(raw_frames, key=get_frame_num)
        frame_ids = [name.replace('.jpg', '') for name in frames]

        landmarks_files = [os.path.join(subject_landmarks_dir, f"{fid}.json") for fid in frame_ids]
        if not all(os.path.exists(p) for p in landmarks_files):
            per_frame = [extract_face_landmarks(os.path.join(sequence_path, name), box) for name in frames]
            n_missing = sum(1 for lm in per_frame if lm is None)
            if n_missing:
                logger.info(f"{sequence_path}: landmarks missing in {n_missing}/{len(frames)} frames, filled from neighboring frames")
            per_frame = fill_missing_landmarks(per_frame)
            for path, lm in zip(landmarks_files, per_frame):
                if lm is not None:
                    with open(path, 'w') as f:
                        json.dump({"landmarks": lm}, f)

        for i in range(1, len(frames)):
            optical_flow_file = os.path.join(subject_optical_flow_dir, f"{frame_ids[i]}.npz")
            if not os.path.exists(optical_flow_file):
                flow = extract_optical_flow_crop(
                    os.path.join(sequence_path, frames[i - 1]),
                    os.path.join(sequence_path, frames[i]),
                    box
                )
                if flow is not None:
                    np.savez_compressed(optical_flow_file, flow=flow.astype(np.float16))

def select_sequence_start(onset, apex, offset, total_frames, sequence_length, loop):
    expression_duration = offset - onset + 1
    if expression_duration >= sequence_length:
        max_start = offset - sequence_length + 1
        min_start = max(0, onset)
        if loop == 0:
            ideal_start = apex - sequence_length // 2
        else:
            range_width = max_start - min_start
            ideal_start = min_start + random.randint(0, range_width) if range_width > 0 else min_start
    else:
        ideal_start = apex - sequence_length // 2
        if loop > 0:
            max_offset = min(sequence_length // 4, onset - ideal_start, ideal_start + sequence_length - offset - 1)
            if max_offset > 0:
                ideal_start += random.randint(-max_offset, max_offset)

    return max(0, min(ideal_start, total_frames - sequence_length))

def create_and_save_sequence_samples(sequence_info, valid_classes):

    logger.info("Creating standardized sequence samples and saving them to the pool...")
    all_sequence_records = []

    for emotion in valid_classes:
        emotion_dir = os.path.join(sequences_dir, emotion)
        makedir(emotion_dir)
        usable = []
        for seq in sequence_info[emotion]:
            sequence_path = os.path.join(raw_data_dir, f"{seq['subject']}", seq['filename'])
            if not os.path.exists(sequence_path):
                logger.warning(f"{emotion}: sequence directory not found, skipping {sequence_path}")
                continue
            if get_crop_box(sequence_path) is None:
                logger.warning(f"{emotion}: no face found, skipping {sequence_path}")
                continue
            raw_frames = [f for f in os.listdir(sequence_path) if f.lower().endswith('.jpg')]
            frames = sorted(raw_frames, key=get_frame_num)
            if len(frames) < SEQUENCE_LENGTH:
                logger.warning(f"{emotion}: fewer than {SEQUENCE_LENGTH} frames, skipping {sequence_path} ({len(frames)} frames)")
                continue
            usable.append((seq, sequence_path, frames))

        if not usable:
            logger.warning(f"{emotion}: no usable sequences, skipping this class")
            continue

        num_sequences = len(usable)
        per_subject_count = defaultdict(int)
        for seq, _, _ in usable:
            per_subject_count[seq['subject']] += 1
        worst_train_count = max(1, num_sequences - max(per_subject_count.values()))
        extra_loops = max(0, int(np.ceil(MIN_SEQUENCES / worst_train_count)) - 1)
        logger.info(f"{emotion}: {num_sequences} usable original sequences, {worst_train_count} original training sequences in the worst fold, "
                    f"1 round of original samples + {extra_loops} rounds of resampled samples")

        written_paths = {}

        for loop in range(extra_loops + 1):
            is_resampled = loop > 0
            for seq, sequence_path, frames in usable:
                subject = seq['subject']
                filename = seq['filename']

                start_idx = select_sequence_start(seq['onset'], seq['apex'], seq['offset'],
                                                  len(frames), SEQUENCE_LENGTH, loop)
                selected_frames = frames[start_idx:start_idx + SEQUENCE_LENGTH]
                if len(selected_frames) != SEQUENCE_LENGTH:
                    continue

                sequence_id = f"{subject}_{filename}_loop{loop}_start{start_idx}"
                cache_key = (subject, filename, start_idx)
                frames_path = written_paths.get(cache_key)

                if frames_path is None:
                    frames_path = os.path.join(emotion_dir, f"{sequence_id}_frames.npy")
                    if not os.path.exists(frames_path):
                        sequence_data = []
                        valid = True
                        for frame_name in selected_frames:
                            img_processed = preprocess_image(os.path.join(sequence_path, frame_name), get_crop_box(sequence_path))
                            if img_processed is None:
                                valid = False
                                break
                            sequence_data.append(img_processed)
                        if not valid or len(sequence_data) != SEQUENCE_LENGTH:
                            continue
                        np.save(frames_path, np.array(sequence_data))
                    written_paths[cache_key] = frames_path

                frame_info = [{
                    'subject': subject,
                    'filename': filename,
                    'frame_id': frame_name.replace('.jpg', '')
                } for frame_name in selected_frames]

                all_sequence_records.append({
                    'seq_id': sequence_id,
                    'subject': subject,
                    'emotion': emotion,
                    'emotion_idx': valid_classes.index(emotion),
                    'frames_path': frames_path,
                    'frame_info': frame_info,
                    'loop': loop,
                    'is_resampled': is_resampled
                })

    n_orig = sum(1 for r in all_sequence_records if not r['is_resampled'])
    n_resampled = len(all_sequence_records) - n_orig
    logger.info(f"Sample pool generated: {n_orig} original samples, {n_resampled} resampled samples "
                f"(resampled samples only go into the training set)")
    return all_sequence_records

def main():
    try:
        makedir(sequences_dir)
        makedir(optical_flow_dir)
        makedir(landmarks_dir)
        valid_classes, sequence_info = analyze_class_distribution()
        preprocess_all_images()
        random.seed(RANDOM_SEED)
        all_records = create_and_save_sequence_samples(sequence_info, valid_classes)
        logger.info("Preprocessing finished")
        print("Preprocessing finished")
    except Exception as e:
        logger.error(f"Error during processing: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())

if __name__ == '__main__':
    main()