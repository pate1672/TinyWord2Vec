# Word2Vec Reproduction

Reproduction of Mikolov et al., "Efficient Estimation of Word Representations in Vector Space," ICLR 2013.

## Dependencies

```
pip install torch numpy scikit-learn
```

## Code Structure

```
huffman.py          - Huffman tree construction for hierarchical softmax
data_loader.py      - Text8 dataset download, vocabulary building, index conversion
skipgram.py         - Skip-gram dataset and model
cbow.py             - CBOW dataset and model
train_skipgram.py   - Training script for Skip-gram
train_cbow.py       - Training script for CBOW
eval_analogies.py   - Evaluation on the Semantic-Syntactic Word Relationship test set
```

Output folders (created automatically):
```
data/               - Text8 corpus and word-test.txt (downloaded automatically)
models/             - Saved model checkpoints (.pt files)
evaluations/        - Evaluation result text files
```

## Running

### Step 1 — Configure

At the top of `train_cbow.py` or `train_skipgram.py`, set:

```python
EMBEDDING_DIM = 100       # e.g. 50, 100, 300, 600
MAX_TOKENS    = None      # None = full ~17M corpus; set e.g. 3_500_000 to use less
```

### Step 2 — Train

```
python train_cbow.py <output_name.pt>
python train_skipgram.py <output_name.pt>
```

Model is saved to `models/<output_name.pt>`. Both datasets download automatically on first run.

Example:
```
python train_cbow.py cbow_d100.pt
python train_skipgram.py skipgram_d100.pt
```

### Step 3 — Evaluate

```
python eval_analogies.py <model_name.pt>
```

Reads from `models/<model_name.pt>`, writes results to `evaluations/eval_<model_name>.txt`.

Example:
```
python eval_analogies.py cbow_d100.pt
python eval_analogies.py skipgram_d100.pt
```

## Data Sources

If automatic download fails, the datasets can be downloaded manually:

- **Text8**: http://mattmahoney.net/dc/text8.zip — extract and place `text8` in `data/`
- **word-test.txt**: https://www.fit.vut.cz/person/imikolov/public/rnnlm/word-test.v1.txt — download, rename to `word-test.txt`, and place in `data/`

## Authorship

This code was written for ECE 57000 by Dev Patel. No external word2vec implementation was copied.
