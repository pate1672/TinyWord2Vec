"""
Text8 dataset loader for Word2Vec training.
"""

import urllib.request
import zipfile
import os
from collections import Counter


class Text8Dataset:
    """
    Downloads, preprocesses, and indexes the Text8 corpus.
    """

    def __init__(self, vocab_size=5000, min_count=5, max_tokens=None, data_dir='./data'):
        """
            vocab_size is the maximum vocabulary size
            min_count is the minimum word frequency to include
            max_tokens: if set, truncate data to this many words before building the vocabulary
            data_dir is the directory for data storage
        """
        os.makedirs(data_dir, exist_ok=True)
        text_path = os.path.join(data_dir, 'text8')

        # download and extract Text8 if not already present
        if not os.path.exists(text_path):
            zip_path = os.path.join(data_dir, 'text8.zip')
            print("Downloading Text8...")
            urllib.request.urlretrieve('http://mattmahoney.net/dc/text8.zip', zip_path)
            with zipfile.ZipFile(zip_path, 'r') as z:
                z.extractall(data_dir)

        with open(text_path, 'r') as f:
            words = f.read().split()
        if max_tokens is not None:
            words = words[:max_tokens]

        # Build vocabulary from the most frequent words above min_count
        word_counts = Counter(words)
        vocab_words = [w for w, c in word_counts.most_common(vocab_size) if c >= min_count]

        self.word_to_idx  = {w: i for i, w in enumerate(vocab_words)}
        self.idx_to_word  = {i: w for w, i in self.word_to_idx.items()}
        self.word_counts  = word_counts
        self.vocab_size   = len(self.word_to_idx)
        self.data         = [self.word_to_idx[w] for w in words if w in self.word_to_idx]

        print(f"Vocabulary: {self.vocab_size:,} words  |  Tokens: {len(self.data):,}")

    def get_vocab_size(self):
        return self.vocab_size

    def get_data(self):
        return self.data

    def word_to_index(self, word):
        return self.word_to_idx.get(word)

    def index_to_word(self, idx):
        return self.idx_to_word.get(idx)
