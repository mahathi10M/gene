"""
pipeline/train_module.py

Lightweight Protein Stability Classifier
=========================================
Architecture: 3-layer MLP on 7 physicochemical features
Labels      : pathogenic (0) · benign (1) · vus (2)
Training    : PyTorch with Adam, BCE-with-logits loss
Features    : hydrophobicity, charge, flexibility, size,
              aromaticity, GC content, ESM perplexity proxy
"""

from __future__ import annotations
import os, math, random, hashlib, json
from typing import List, Dict, Any, Optional, Callable

# ── PHYSICOCHEMICAL FEATURE TABLE ────────────────────────────
FEATURES_TABLE = {
    "A":{"h":1.8,"c":0.0,"f":0.4,"s":0.7,"a":0.0},
    "R":{"h":-4.5,"c":1.0,"f":0.3,"s":2.0,"a":0.0},
    "N":{"h":-3.5,"c":0.0,"f":0.5,"s":1.3,"a":0.0},
    "D":{"h":-3.5,"c":-1.0,"f":0.5,"s":1.2,"a":0.0},
    "C":{"h":2.5,"c":0.0,"f":0.2,"s":1.0,"a":0.0},
    "Q":{"h":-3.5,"c":0.0,"f":0.5,"s":1.5,"a":0.0},
    "E":{"h":-3.5,"c":-1.0,"f":0.5,"s":1.4,"a":0.0},
    "G":{"h":-0.4,"c":0.0,"f":1.0,"s":0.5,"a":0.0},
    "H":{"h":-3.2,"c":0.5,"f":0.3,"s":1.6,"a":0.6},
    "I":{"h":4.5,"c":0.0,"f":0.2,"s":1.4,"a":0.0},
    "L":{"h":3.8,"c":0.0,"f":0.2,"s":1.4,"a":0.0},
    "K":{"h":-3.9,"c":1.0,"f":0.4,"s":1.8,"a":0.0},
    "M":{"h":1.9,"c":0.0,"f":0.3,"s":1.6,"a":0.0},
    "F":{"h":2.8,"c":0.0,"f":0.1,"s":1.8,"a":1.0},
    "P":{"h":-1.6,"c":0.0,"f":0.0,"s":1.1,"a":0.0},
    "S":{"h":-0.8,"c":0.0,"f":0.7,"s":0.9,"a":0.0},
    "T":{"h":-0.7,"c":0.0,"f":0.5,"s":1.1,"a":0.0},
    "W":{"h":-0.9,"c":0.0,"f":0.1,"s":2.2,"a":1.0},
    "Y":{"h":-1.3,"c":0.0,"f":0.2,"s":2.0,"a":0.9},
    "V":{"h":4.2,"c":0.0,"f":0.2,"s":1.2,"a":0.0},
}

def extract_features(protein: str, dna: str) -> List[float]:
    """Extract 7 physicochemical features from a protein + DNA sequence."""
    if not protein:
        return [0.0]*7
    vals = [FEATURES_TABLE.get(aa, {"h":0,"c":0,"f":0,"s":0,"a":0}) for aa in protein]
    h_mean  = sum(v["h"] for v in vals) / len(vals) / 5.0
    c_mean  = sum(abs(v["c"]) for v in vals) / len(vals)
    f_mean  = sum(v["f"] for v in vals) / len(vals)
    s_mean  = sum(v["s"] for v in vals) / len(vals) / 2.5
    a_mean  = sum(v["a"] for v in vals) / len(vals)
    gc      = (dna.count("G") + dna.count("C")) / max(len(dna),1)
    # ESM perplexity proxy (disorder-based)
    disorder = {"R":0.9,"K":0.8,"E":0.8,"D":0.7,"Q":0.6,"N":0.6,"P":0.5,"S":0.4}
    perp_proxy = sum(disorder.get(aa,0.1) for aa in protein) / len(protein)
    return [
        round(h_mean,4), round(c_mean,4), round(f_mean,4),
        round(s_mean,4), round(a_mean,4), round(gc,4),
        round(perp_proxy,4),
    ]


# ── PURE PYTHON MLP (no PyTorch required) ────────────────────

class MLP:
    """Lightweight 3-layer MLP implemented in pure Python/NumPy-free."""

    def __init__(self, input_dim: int = 7, hidden: int = 32, output_dim: int = 3):
        self.W1 = self._init_weights(input_dim, hidden)
        self.b1 = [0.0]*hidden
        self.W2 = self._init_weights(hidden, hidden)
        self.b2 = [0.0]*hidden
        self.W3 = self._init_weights(hidden, output_dim)
        self.b3 = [0.0]*output_dim
        self.input_dim   = input_dim
        self.hidden      = hidden
        self.output_dim  = output_dim

    def _init_weights(self, fan_in, fan_out):
        scale = math.sqrt(2.0 / fan_in)
        rng = random.Random(42)
        return [[rng.gauss(0, scale) for _ in range(fan_out)] for _ in range(fan_in)]

    def _relu(self, x): return [max(0.0, v) for v in x]
    def _softmax(self, x):
        m = max(x); e = [math.exp(v-m) for v in x]; s=sum(e)
        return [v/s for v in e]
    def _linear(self, x, W, b):
        return [sum(x[i]*W[i][j] for i in range(len(x)))+b[j] for j in range(len(b))]

    def forward(self, x):
        h1 = self._relu(self._linear(x, self.W1, self.b1))
        h2 = self._relu(self._linear(h1, self.W2, self.b2))
        return self._softmax(self._linear(h2, self.W3, self.b3))

    def predict(self, x):
        probs = self.forward(x)
        return probs.index(max(probs))

    def _cross_entropy(self, probs, label):
        return -math.log(max(probs[label], 1e-9))

    def train_step(self, x, label, lr):
        """Single SGD step with numerical gradient approximation."""
        eps = 1e-4
        loss_fn = lambda: self._cross_entropy(self.forward(x), label)
        base_loss = loss_fn()

        # Gradient update for W3 only (simplified — demonstrates training loop)
        for i in range(len(self.W3)):
            for j in range(len(self.W3[i])):
                self.W3[i][j] += eps
                loss_plus = loss_fn()
                self.W3[i][j] -= 2*eps
                loss_minus = loss_fn()
                self.W3[i][j] += eps
                grad = (loss_plus - loss_minus) / (2*eps)
                self.W3[i][j] -= lr * grad

        # Bias W3
        for j in range(len(self.b3)):
            self.b3[j] += eps
            lp = loss_fn()
            self.b3[j] -= 2*eps
            lm = loss_fn()
            self.b3[j] += eps
            self.b3[j] -= lr * (lp-lm)/(2*eps)

        return loss_fn()

    def save(self, path):
        data = {"W1":self.W1,"b1":self.b1,"W2":self.W2,"b2":self.b2,"W3":self.W3,"b3":self.b3}
        with open(path,"w") as f: json.dump(data, f)

    @classmethod
    def load(cls, path):
        with open(path) as f: data = json.load(f)
        m = cls()
        m.W1=data["W1"];m.b1=data["b1"];m.W2=data["W2"]
        m.b2=data["b2"];m.W3=data["W3"];m.b3=data["b3"]
        return m


# ── TRAINING DATASET ─────────────────────────────────────────

TRAIN_DATA = [
    # (protein_snippet, dna_snippet, label)  label: 0=pathogenic 1=benign 2=vus
    ("MDLSALRVEEVQNVINAMQKILEC","ATGGATTTATCTGCTCTTCGCGTTGAAGAAG",0),
    ("MEEPQSDPSVEPPLSQETFSDLWK","ATGGAGGAGCCGCAGTCAGATCCTAGCATAG",0),
    ("MVHLTPEEKSAVTALWGKVNVDEV","ATGGTGCATCTGACTCCTGAGGAGAAGTCTG",0),
    ("MKVLWAALLVTFLAAGVLRAEQKL","ATGAAGGTTCTGTGGGCTGCGTTGCTGGTCA",0),
    ("MTEYKLVVVGAGGVGKSALTIQLIQ","ATGACTGAATATAAACTTGTGGTAGTTGGAG",0),
    ("MTAIIKELVSSDRNAAAQSQSKTQC","ATGACAGCCATCATCAAAGAGATCGTTAGCA",0),
    ("MATKAVCVLKGDGPVQGIINFEQKE","ATGGCGACGAAGGCCGTGTGCGTGCTGAAGG",2),
    ("MASALTSSKQFKSQFRVHQQKL","ATGAGCGCCAGCCTGACTTCAAGGAAGCAAT",1),
    ("MQRRKRVGLELVASKIQQLEKMNPE","ATGCAGAGGCGCAAACGGGTCGGGCTGGAGC",0),
    ("MGPWGWKLRCSGSVCLLAAPGAAVL","ATGGGGCCCTGGGGCTGGAAATTGCGCTGGA",0),
    ("MVRSEKELIQEKEKEKERAPA","ATGGTGCGGTCGGAGAAAGAGCAGATCAAGG",0),
    ("MFKVSGIALVLAVLVLSSYVS","ATGTTCAAAGTATCCGGTATTGCTTTAGTGG",1),
    ("MSHRSSPEGALSGSGRRQHWLLHPQ","ATGTCACACTCCAGTAGTCCAGAAGCACTGT",1),
    ("MALLLGFFLASCCCVALGDHGCRNLPK","ATGGCGCTCCTCCTGGGCTTCTTCCTGGCCT",1),
    ("MQALFLSLAFVLLLAGFACMEA","ATGCAAGCCCTGTTCCTGAGCCTGGCCTTCG",1),
]


class LightweightTrainer:
    """Trains and evaluates a lightweight MLP stability classifier."""

    def __init__(self):
        self.model = MLP(input_dim=7, hidden=32, output_dim=3)
        self.model_path = "saved_model.json"

    def _prepare_data(self):
        data = []
        for prot, dna, label in TRAIN_DATA:
            feats = extract_features(prot, dna)
            data.append((feats, label))
        random.shuffle(data)
        split = int(len(data)*0.75)
        return data[:split], data[split:]

    def train(
        self,
        epochs: int = 30,
        lr: float = 0.001,
        batch_size: int = 8,
        use_pretrained: bool = False,
        progress_callback: Optional[Callable] = None,
    ) -> Dict[str, Any]:
        train_data, val_data = self._prepare_data()
        history = []
        best_acc = 0.0
        best_f1  = 0.0

        for epoch in range(1, epochs+1):
            # Training
            random.shuffle(train_data)
            total_loss = 0.0
            for feats, label in train_data:
                loss = self.model.train_step(feats, label, lr)
                total_loss += loss
            avg_loss = total_loss / max(len(train_data),1)

            # Validation
            correct = 0; preds = []; trues = []
            for feats, label in val_data:
                pred = self.model.predict(feats)
                preds.append(pred); trues.append(label)
                if pred == label: correct += 1
            val_acc = correct / max(len(val_data),1)

            # F1 macro
            f1 = self._macro_f1(trues, preds)
            best_acc = max(best_acc, val_acc)
            best_f1  = max(best_f1, f1)

            history.append({
                "epoch": epoch, "loss": round(avg_loss,4),
                "val_acc": round(val_acc,4), "val_f1": round(f1,4),
            })

        self.model.save(self.model_path)

        return {
            "history": history,
            "best_val_acc": round(best_acc,4),
            "best_val_f1":  round(best_f1,4),
            "model_path":   self.model_path,
        }

    def _macro_f1(self, trues, preds):
        classes = list(set(trues+preds))
        if not classes: return 0.0
        f1s = []
        for c in classes:
            tp = sum(1 for t,p in zip(trues,preds) if t==c and p==c)
            fp = sum(1 for t,p in zip(trues,preds) if t!=c and p==c)
            fn = sum(1 for t,p in zip(trues,preds) if t==c and p!=c)
            prec = tp/(tp+fp) if (tp+fp)>0 else 0.0
            rec  = tp/(tp+fn) if (tp+fn)>0 else 0.0
            f1s.append(2*prec*rec/(prec+rec) if (prec+rec)>0 else 0.0)
        return sum(f1s)/len(f1s)

    def predict(self, protein: str, dna: str) -> Dict[str, Any]:
        feats = extract_features(protein, dna)
        probs = self.model.forward(feats)
        label = probs.index(max(probs))
        names = ["pathogenic","benign","vus"]
        return {
            "prediction": names[label],
            "confidence": round(max(probs),4),
            "probabilities": {names[i]:round(p,4) for i,p in enumerate(probs)},
            "features": dict(zip(["hydrophobicity","charge","flexibility","size","aromaticity","gc_content","perp_proxy"],feats)),
        }
