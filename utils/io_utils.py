# -*- coding: utf-8 -*-
from pathlib import Path
import json,random
import numpy as np

def ensure_dir(path):
    p=Path(path); p.mkdir(parents=True,exist_ok=True); return p

def save_json(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with open(path,"w",encoding="utf-8") as f: json.dump(obj,f,ensure_ascii=False,indent=2)

def set_global_seed(seed):
    random.seed(seed); np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark=True
    except Exception: pass

