"""
Evaluate a trained model on the test set.

Analogy method: nearest word to vec(b) - vec(a) + vec(c), excluding a b and c. Scored correct only if the nearest word exactly matches the expected answer.
"""

import urllib.request
import os
import sys
import io
import contextlib
import torch
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from collections import defaultdict, Counter
from huffman import build_huffman_tree
from skipgram import SkipGramModel
from cbow import CBOWModel


def load_model(model_path):
    checkpoint    = torch.load(model_path, map_location='cpu')
    vocab_size    = checkpoint['vocab_size']
    embedding_dim = checkpoint['embedding_dim']
    word_to_idx   = checkpoint['word_to_idx']
    idx_to_word   = checkpoint['idx_to_word']
    model_type    = checkpoint.get('model_type', 'skipgram')

    word_counts = checkpoint.get('word_counts') or  Counter({idx_to_word[i]: vocab_size - i for i in range(vocab_size)})
    codes, paths, num_internal = build_huffman_tree(word_counts, idx_to_word, vocab_size)

    if model_type == 'cbow':
        model = CBOWModel(vocab_size, embedding_dim, codes, paths, num_internal)
    else:
        model = SkipGramModel(vocab_size, embedding_dim, codes, paths, num_internal)

    for buf in ('path_tensor', 'signs_tensor', 'mask_tensor'):
        if buf in checkpoint:
            setattr(model, buf, checkpoint[buf])

    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    return model, word_to_idx, idx_to_word, vocab_size, model_type, checkpoint.get('num_tokens'), checkpoint.get('training_time')

# downloads the file which has the test data
def download_test_file(path):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        url = 'https://www.fit.vut.cz/person/imikolov/public/rnnlm/word-test.v1.txt'
        print(f"Downloading word-test.txt...")
        urllib.request.urlretrieve(url, path)

# basic parsing
def parse_test_file(path):
    categories  = defaultdict(list)
    current_cat = None
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('//'):
                continue
            if line.startswith(':'):
                current_cat = line[1:].strip()
                continue
            parts = line.lower().split()
            if len(parts) == 4 and current_cat is not None:
                categories[current_cat].append(tuple(parts))
    return categories


def evaluate(model, word_to_idx, categories):
    all_embeddings = model.get_all_embeddings()
    results = {}

    for cat, questions in categories.items():
        correct = total = skipped = 0
        for word_a, word_b, word_c, word_d in questions:
            idx_a = word_to_idx.get(word_a)
            idx_b = word_to_idx.get(word_b)
            idx_c = word_to_idx.get(word_c)
            idx_d = word_to_idx.get(word_d)
            if None in (idx_a, idx_b, idx_c, idx_d):
                skipped += 1
                continue
            total += 1
            target = all_embeddings[idx_b] - all_embeddings[idx_a] + all_embeddings[idx_c]
            sims   = cosine_similarity([target], all_embeddings)[0]
            sims[idx_a] = sims[idx_b] = sims[idx_c] = -np.inf
            if np.argmax(sims) == idx_d:
                correct += 1
        results[cat] = {'correct': correct, 'total': total, 'skipped': skipped}

    return results


def print_results(results):
    semantic_cats = {'capital-common-countries', 'capital-world', 'currency', 'city-in-state', 'family'}

    sem_correct = sem_total = sem_skipped = 0
    syn_correct = syn_total = syn_skipped = 0

    for cat, r in results.items():
        if cat in semantic_cats:
            sem_correct += r['correct']; sem_total += r['total']; sem_skipped += r['skipped']
        else:
            syn_correct += r['correct']; syn_total += r['total']; syn_skipped += r['skipped']

    all_correct = sem_correct + syn_correct
    all_total   = sem_total   + syn_total
    all_skipped = sem_skipped + syn_skipped

    sem_acc = 100 * sem_correct / sem_total if sem_total else 0.0
    syn_acc = 100 * syn_correct / syn_total if syn_total else 0.0
    all_acc = 100 * all_correct / all_total if all_total else 0.0

    print(f"{'':20} {'Correct':>8} {'Total':>8} {'Skipped':>8} {'Acc%':>7}")
    print(f"  {'Semantic':<18} {sem_correct:>8} {sem_total:>8} {sem_skipped:>8} {sem_acc:>6.1f}%")
    print(f"  {'Syntactic':<18} {syn_correct:>8} {syn_total:>8} {syn_skipped:>8} {syn_acc:>6.1f}%")
    print(f"  {'Overall':<18} {all_correct:>8} {all_total:>8} {all_skipped:>8} {all_acc:>6.1f}%")


if __name__ == '__main__':
    import os
    model_name  = sys.argv[1] if len(sys.argv) > 1 else 'skipgram_model.pt'
    model_path  = os.path.join('models', model_name)
    test_path   = sys.argv[2] if len(sys.argv) > 2 else os.path.join('data', 'word-test.txt')
    os.makedirs('evaluations', exist_ok=True)
    default_out = 'eval_' + os.path.splitext(model_name)[0] + '.txt'
    output_path = os.path.join('evaluations', sys.argv[3] if len(sys.argv) > 3 else default_out)

    model, word_to_idx, idx_to_word, vocab_size, model_type, num_tokens, training_time = load_model(model_path)

    print(f"Model: {model_type}  |  vocab={vocab_size:,}  dim={model.embedding_dim}", end='')
    if num_tokens:    print(f"  tokens={num_tokens:,}", end='')
    if training_time: print(f"  time={training_time:.1f}s", end='')
    print()

    download_test_file(test_path)
    categories = parse_test_file(test_path)
    print(f"Test questions: {sum(len(v) for v in categories.values()):,} ({len(categories)} categories)\n")

    results = evaluate(model, word_to_idx, categories)

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        print_results(results)
        
    output = buf.getvalue()
    print(output)
    
    with open(output_path, 'w') as f:
        f.write(f"Model:     {model_path}\n")
        f.write(f"Test file: {test_path}\n\n")
        f.write(output)
    print(f"Results written to {output_path}")
