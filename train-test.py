import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import os
import sys
import json
import configparser
import time
from datetime import datetime
from tqdm import tqdm
from sklearn.metrics import f1_score
NUM_EPOCHS = 300
BATCH_SIZE = 8
LEARNING_RATE = 0.0001
TARGET_SUB = "all"
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if current_dir not in sys.path:
    sys.path.append(current_dir)
if parent_dir not in sys.path:
    sys.path.append(parent_dir)
from utils.dataset_loader import CASME2Dataset
from models.microexpression_model import MicroExpressionModel

def get_run_dir(model_name="MicroExpModel"):
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    return os.path.join(current_dir, 'models', 'weights', f"{model_name}_LOSO_{timestamp}")

def train_one_epoch(model, train_loader, criterion, optimizer, device):
    model.train()
    running_loss, corrects, total_samples = 0.0, 0, 0
    all_predictions, all_labels = [], []
    epoch_start_time = time.time()
    step_times = []

    progress_bar = tqdm(train_loader, desc='Training', ncols=100)

    for images, landmarks, flows, labels in progress_bar:
        step_start_time = time.time()
        current_lr = optimizer.param_groups[0]['lr']

        images = images.to(device)
        landmarks = landmarks.to(device)
        flows = flows.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images, landmarks, flows)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        step_times.append((time.time() - step_start_time) * 1000)
        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs.data, 1)
        total_samples += labels.size(0)
        corrects += (predicted == labels).sum().item()

        all_predictions.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

        current_loss = running_loss / max(1, total_samples)
        current_acc = 100. * corrects / max(1, total_samples)
        progress_bar.set_postfix(Loss=f'{current_loss:.4f}', Acc=f'{current_acc:.2f}%')

    epoch_time = time.time() - epoch_start_time
    avg_step_time = np.mean(step_times)
    epoch_loss = running_loss / max(1, total_samples)
    epoch_acc = corrects / max(1, total_samples)
    epoch_f1 = f1_score(all_labels, all_predictions, average='macro', zero_division=0)

    return epoch_loss, epoch_acc, epoch_f1, epoch_time, avg_step_time, current_lr

def evaluate(model, loader, device):
    model.eval()
    corrects, total_samples = 0, 0
    all_predictions, all_labels = [], []

    with torch.no_grad():
        for images, landmarks, flows, labels in loader:
            images = images.to(device)
            landmarks = landmarks.to(device)
            flows = flows.to(device)
            labels = labels.to(device)

            outputs = model(images, landmarks, flows)
            _, predicted = torch.max(outputs.data, 1)
            total_samples += labels.size(0)
            corrects += (predicted == labels).sum().item()

            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    acc = corrects / max(1, total_samples)
    return acc, all_predictions, all_labels

def train_single_fold(sub_id, config, device):
    project_root = current_dir

    print(f"======sub{sub_id}")

    sequence_length = int(config['PARAMETERS']['sequence_length'])
    valid_classes = config['CLASSES']['valid_classes'].split(',')
    num_classes = len(valid_classes)

    splits_dir = os.path.join(project_root, config['PATHS'].get('splits_dir', 'splits'))
    train_txt = os.path.join(splits_dir, f'cls_train_sub{sub_id}.txt')
    test_txt = os.path.join(splits_dir, f'cls_test_sub{sub_id}.txt')

    if not os.path.exists(train_txt) or not os.path.exists(test_txt):
        print(f"[ERROR] Split file not found: {train_txt} or {test_txt}. Please run prepare_casme2_dataset.py first to generate the data!")
        return None

    full_train_dataset = CASME2Dataset(train_txt, augment=True)
    test_dataset = CASME2Dataset(test_txt)

    if len(full_train_dataset) == 0 or len(test_dataset) == 0:
        print(f"[ERROR] Dataset has 0 samples (Train: {len(full_train_dataset)}, Test: {len(test_dataset)})")
        return None

    train_loader = DataLoader(full_train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    model = MicroExpressionModel(num_classes=num_classes, sequence_length=sequence_length).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, min_lr=1e-6)

    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss, train_acc, train_f1, epoch_time, avg_step_time, current_lr = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        scheduler.step(train_loss)

    test_acc, test_predictions, test_labels = evaluate(model, test_loader, device)

    print(f"\n=== sub{sub_id} complete ===\n")

    return {
        'subject': sub_id,
        'test_accuracy': test_acc * 100,
        'predictions': test_predictions,
        'labels': test_labels,
    }

def main():
    torch.manual_seed(42)
    np.random.seed(42)

    project_root = current_dir
    config_path = os.path.join(project_root, 'config.ini')
    config = configparser.ConfigParser()
    config.read(config_path)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"device: {device}")

    splits_dir = os.path.join(project_root, config['PATHS'].get('splits_dir', 'splits'))
    subjects_file = os.path.join(splits_dir, "subjects.txt")

    if os.path.exists(subjects_file):
        with open(subjects_file, 'r') as f:
            all_subjects = [line.strip().zfill(3) for line in f if line.strip()]
    else:
        all_subjects = [str(TARGET_SUB).strip().zfill(3)]

    if str(TARGET_SUB).strip().lower() == 'all':
        targets = all_subjects
    else:
        target_sub = str(TARGET_SUB).strip().zfill(3)
        targets = [target_sub]

    run_dir = get_run_dir()

    loso_results = []
    for sub in targets:
        res = train_single_fold(sub, config, device)
        if res:
            loso_results.append(res)

    num_classes = len(config['CLASSES']['valid_classes'].split(','))

    macro_acc = float(np.mean([r['test_accuracy'] for r in loso_results]))

    all_true = np.concatenate([np.asarray(r['labels']) for r in loso_results])
    all_pred = np.concatenate([np.asarray(r['predictions']) for r in loso_results])
    uf1 = float(f1_score(all_true, all_pred, labels=list(range(num_classes)),
                         average='macro', zero_division=0))

    os.makedirs(run_dir, exist_ok=True)
    results_path = os.path.join(run_dir, 'results.json')
    with open(results_path, 'w') as f:
        json.dump({
            'macro_acc': macro_acc,
            'uf1': uf1,
        }, f, indent=4)
    print(f"\n all complete")

if __name__ == '__main__':
    main()