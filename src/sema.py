#!/usr/bin/env python3
"""
SEMA VOC Topic Labeler Model
Korean Voice of Customer sentiment analysis using DeBERTa
"""
# Core imports
import os
import re
import pickle
import shutil
import tempfile
import numpy as np
import pandas as pd
from collections import Counter
from tqdm import tqdm

# PyTorch imports
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, TensorDataset, RandomSampler, SequentialSampler

# Transformers imports
from transformers import AutoTokenizer, AutoModelForMaskedLM, AutoConfig
from transformers import RobertaConfig, RobertaModel
from transformers import DebertaV2Config, DebertaV2ForSequenceClassification
from transformers import get_linear_schedule_with_warmup

# Metrics
from torchmetrics import Accuracy, F1Score
from torchmetrics.classification import MultilabelF1Score

# Sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import f1_score

# Visualization (optional)
import seaborn as sns
import matplotlib.pyplot as plt
# Additional utilities
import random
import time
import datetime
# Enable tqdm for pandas
tqdm.pandas()

class VOC_Dataset2(Dataset):

  def __init__(self, data, tokenizer, max_token_len=512):
    self.tokenizer = tokenizer
    self.data = data
    self.max_token_len = max_token_len
    
  def __len__(self):
    return len(self.data)

  def __getitem__(self, index):
    data_row = self.data.iloc[index]

    voc_text   = data_row.VOC
    voc_labels = data_row.label

    encoding = self.tokenizer.encode_plus(voc_text,
                                          add_special_tokens=True,
                                          max_length=self.max_token_len,
                                          return_token_type_ids=False,
                                          padding="max_length",
                                          truncation=True,
                                          return_attention_mask=True,
                                          return_tensors='pt')

    return dict(voc_text=voc_text,
                input_ids=encoding["input_ids"].flatten(),
                attention_mask=encoding["attention_mask"].flatten(),
                labels=torch.FloatTensor(voc_labels))

class VOC_DataModule:
  def __init__(self, train_df, test_df, tokenizer, batch_size=4, max_token_len=200):
    self.batch_size = batch_size
    self.train_df = train_df
    self.test_df = test_df
    self.tokenizer = tokenizer
    self.max_token_len = max_token_len
    self.test_dataset  = VOC_Dataset2(self.test_df, self.tokenizer, self.max_token_len)

  def setup(self, stage=None):
    self.train_dataset = VOC_Dataset2(self.train_df, self.tokenizer, self.max_token_len)         
    self.test_dataset  = VOC_Dataset2(self.test_df, self.tokenizer, self.max_token_len)
    
  def train_dataloader(self):
    return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True)
    
  def val_dataloader(self):
    return DataLoader(self.test_dataset, batch_size=self.batch_size)
    
  def test_dataloader(self):
    return DataLoader(self.test_dataset, batch_size=self.batch_size)
  
  def predict_dataloader(self):
    return DataLoader(self.test_dataset, batch_size=self.batch_size)

def _on_drive(path):
  """True when the file is under the Google Drive mount of Colab (/content/drive)."""
  return os.path.realpath(path).startswith('/content/drive/')

def _copy_with_progress(src, dst, chunk=64 * 1024 * 1024, step=10):
  """Copy src to dst and print progress every `step` percent, so a long copy never looks like a hang."""
  total = max(os.path.getsize(src), 1)
  part = dst + '.part'   # the real name appears only after the copy is complete
  done, started, next_pct = 0, time.time(), step
  with open(src, 'rb') as fin, open(part, 'wb') as fout:
    while True:
      buf = fin.read(chunk)
      if not buf:
        break
      fout.write(buf)
      done += len(buf)
      pct = done * 100 // total
      if pct >= next_pct and done < total:
        speed = done / max(time.time() - started, 1e-6)
        print(f"  모델 파일 복사 {pct}% ({done/1e9:.1f}/{total/1e9:.1f}GB, 초당 {speed/1e6:.0f}MB, 남은 시간 약 {(total-done)/speed/60:.1f}분)", flush=True)
        next_pct = pct // step * step + step
  os.replace(part, dst)
  print(f"  모델 파일 복사 완료 ({total/1e9:.1f}GB, {time.time()-started:.0f}초)", flush=True)

def _local_checkpoint(path):
  """Return the path to read the checkpoint from.

  A checkpoint on Google Drive is first copied to the Colab local disk: Drive reads are slow and can fail
  halfway, and a memory-mapped file that fails to read stops the process without any message.
  The copy runs in order and prints progress. Set SEMA_COPY_CKPT=1 to always copy, 0 to never copy.
  """
  mode = os.environ.get('SEMA_COPY_CKPT', 'auto')
  if mode == '0' or (mode == 'auto' and not _on_drive(path)):
    return path
  local = os.path.join(tempfile.gettempdir(), os.path.basename(path))
  size = os.path.getsize(path)
  if os.path.exists(local) and os.path.getsize(local) == size:
    print(f"  이미 복사해 둔 모델 파일을 사용합니다: {local}", flush=True)
    return local
  free = shutil.disk_usage(os.path.dirname(local)).free
  if free < size * 1.05:
    print(f"  코랩 디스크 여유({free/1e9:.1f}GB)가 모델 파일({size/1e9:.1f}GB)보다 작아, 복사하지 않고 원래 위치에서 읽습니다.", flush=True)
    return path
  print(f"  모델 파일({size/1e9:.1f}GB)을 코랩 디스크로 먼저 복사합니다. 몇 분 걸리니 중지하지 말고 기다려 주세요.", flush=True)
  _copy_with_progress(path, local)
  return local

class VOC_TopicLabeler(nn.Module):
  def __init__(self, n_classes=None, n_training_steps=None, n_warmup_steps=10000, model = None, pretrained=True):
    super().__init__()
    # self.config = config

    self.config = AutoConfig.from_pretrained('{model}'.format(model = model), output_hidden_states=True)
    if pretrained:
      self.model = AutoModelForMaskedLM.from_pretrained('{model}'.format(model = model), config=self.config)
    else:
      # Structure only: load_from_checkpoint overwrites every weight, so skip the 1.56GB pretrained download.
      # from_config follows the config's bfloat16 dtype; .float() matches from_pretrained's float32 default
      # (the only unsaved buffer, position_ids, is int64 and is left untouched).
      self.model = AutoModelForMaskedLM.from_config(self.config).float()

    self.classifier = nn.Linear(self.model.config.hidden_size, n_classes)
    self.n_training_steps = n_training_steps
    self.n_warmup_steps = n_warmup_steps
    self.criterion = nn.BCEWithLogitsLoss() #nn.BCELoss() with sigmoid layer 
    self.dropout = nn.Dropout(self.config.hidden_dropout_prob) 
    self.dense = nn.Linear(self.model.config.hidden_size, self.model.config.hidden_size)
    self.activation = nn.Tanh()
    self.acc = F1Score(task='multilabel', num_labels=n_classes)
    self.training_step_outputs = []


  def _classify(self, cls_hidden):
    return self.classifier(self.dropout(self.activation(self.dense(cls_hidden))))

  def forward(self, input_ids, attention_mask, labels=None):
    output = self.model(input_ids, attention_mask=attention_mask)
    last_hidden_state = output.hidden_states[-1]
    pooled_output = self._classify(last_hidden_state[:,0])
    loss = 0
    if labels is not None:
        loss = self.criterion(pooled_output, labels)
    return loss, torch.sigmoid(pooled_output)

  def predict(self, dataloader, device='cuda'):
    """Run inference on a dataloader.

    Gives the same probabilities as forward(), with two shortcuts that matter on CPU:
    - padding columns that no row in the batch uses are dropped (the dataset pads every row to max_token_len);
    - only the encoder runs, because the classifier reads the last layer's [CLS] vector and never
      needs the masked-LM head's 64,100-word scores.
    """
    self.eval()
    predictions = []
    encoder = self.model.base_model

    with torch.no_grad():
      for batch in tqdm(dataloader, desc="Inference", unit="batch"):
        attention_mask = batch["attention_mask"]
        used = attention_mask.any(dim=0)
        input_ids = batch["input_ids"][:, used].to(device)
        attention_mask = attention_mask[:, used].to(device)

        hidden = encoder(input_ids, attention_mask=attention_mask, output_hidden_states=False).last_hidden_state
        predictions.append(torch.sigmoid(self._classify(hidden[:, 0])).cpu())

    return predictions

  @classmethod
  def load_from_checkpoint(cls, checkpoint_path, **kwargs):
    """Load model from checkpoint file.

    The Lightning checkpoint (about 9.4GB) holds the weights (about 3.1GB) plus Adam optimizer
    states (about 6.3GB) that inference never uses. Reading it with mmap=True maps the file
    instead of copying it into RAM, so only the weights copied by load_state_dict are read.
    Measured on 12.7GB Colab runtimes: the old code was killed at about 11.1GB of process memory,
    the new code peaks at about 4.8-5.6GB (plus mapped file pages that the OS can drop under pressure).
    A checkpoint on Google Drive is copied to the local disk first (with progress output), see _local_checkpoint.
    """
    kwargs.setdefault('pretrained', False)
    model = cls(**kwargs)

    load_path = _local_checkpoint(checkpoint_path)
    try:
      checkpoint = torch.load(load_path, map_location='cpu', mmap=True, weights_only=False)
    except Exception as e:
      # Some mounted filesystems refuse memory-mapping; a copy on the local disk can always be mapped.
      local_copy = os.path.join(tempfile.gettempdir(), os.path.basename(checkpoint_path))
      print(f"mmap load failed ({e}); copying the checkpoint to {local_copy} and retrying", flush=True)
      if not os.path.exists(local_copy) or os.path.getsize(local_copy) != os.path.getsize(checkpoint_path):
        _copy_with_progress(checkpoint_path, local_copy)
      checkpoint = torch.load(local_copy, map_location='cpu', mmap=True, weights_only=False)

    state_dict = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint
    # strict=True: with pretrained=False every weight starts random, so a missing key must fail loudly.
    model.load_state_dict(state_dict, strict=True)
    del checkpoint, state_dict

    return model

def findall_vec(key,voc):
  try:
    return re.findall(key, voc)[0]
  except:
    return ''

def findall_vec2(df):
  return findall_vec(df['keyword'],df['VOC'])

def filter_etc(df):
  voc_col = df['VOC'].apply(lambda x: re.sub('[^A-Za-z0-9가-힣 ]', '', x))
  filt0 = (voc_col.str.len() < 2).astype(int)
  filt1 = voc_col.apply(lambda x : bool(re.match(r'^[_\W]+$', str(x).replace(' ','')))).astype(int)
  filt2 = voc_col.apply(lambda x : bool(re.match(r'[\d/-]+$', str(x).replace(' ','')))).astype(int)
  filt3 = voc_col.str.replace(' ','').str.split('').fillna('').apply(set).str.len() == 2
  # filt4 = voc_col.progress_apply(lambda x : tuple(Counter(mecab.morphs(x)).keys())).isin(voc_etc.apply(lambda x : tuple(x.keys())))
  return filt0+filt1+filt2+filt3#+filt4
    
def tokenize_text(txt, voc_labels):
  encoding = tokenizer.encode_plus(txt, add_special_tokens=True,
                                        max_length=MAX_LEN,
                                        return_token_type_ids=False,
                                        padding="max_length",
                                        truncation=True,
                                        return_attention_mask=True,
                                        return_tensors='pt')
  
  return encoding["input_ids"].flatten(), encoding["attention_mask"].flatten(), torch.FloatTensor(voc_labels)
pd.options.mode.chained_assignment = None  # default='warn'
