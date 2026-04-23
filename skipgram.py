"""
Skip-gram model with hierarchical softmax.

For each center word, sample R in [1, C] then use the R words on each side as context targets.
"""

import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import Dataset

from huffman import build_huffman_tree


class SkipGramDataset(Dataset):

    def __init__(self, data, window_size=10):
        self.pairs = []
        n = len(data)
        
        for t in range(n):
            R = np.random.randint(1, window_size + 1)
            
            for offset in range(-R, R + 1):
                if offset == 0:
                    continue
                ctx_pos = t + offset
                
                if 0 <= ctx_pos < n:
                    self.pairs.append((data[t], data[ctx_pos]))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        center, context = self.pairs[idx]
        return torch.tensor(center, dtype=torch.long), torch.tensor(context, dtype=torch.long)


class SkipGramModel(nn.Module):

    def __init__(self, vocab_size, embedding_dim, codes, paths, num_internal):
        super().__init__()
        self.vocab_size    = vocab_size
        self.embedding_dim = embedding_dim
        self.embeddings    = nn.Embedding(vocab_size, embedding_dim)
        self.hs_weights    = nn.Embedding(num_internal, embedding_dim)
        self._init_weights()

        # Pre-compute padded buffers for the vectors of hierarchical softmax lookups
        # path_tensor is internal node indices along each word's Huffman path
        # signs_tensor is +1 for left branch (code = 0), -1 for right branch  (code = 1)
        # mask_tensor is 1.0 for valid path positions, 0.0 for padding
        max_path_len = max(len(p) for p in paths)
        path_pad  = np.zeros((vocab_size, max_path_len), dtype=np.int64)
        signs_pad = np.zeros((vocab_size, max_path_len), dtype=np.float32)
        mask_pad  = np.zeros((vocab_size, max_path_len), dtype=np.float32)

        for i in range(vocab_size):
            plen = len(paths[i])
            path_pad[i,  :plen] = paths[i]
            signs_pad[i, :plen] = [1.0 - 2.0 * b for b in codes[i]]  # 0 -> +1, 1 -> -1
            mask_pad[i,  :plen] = 1.0

        self.register_buffer('path_tensor',  torch.from_numpy(path_pad))
        self.register_buffer('signs_tensor', torch.from_numpy(signs_pad))
        self.register_buffer('mask_tensor',  torch.from_numpy(mask_pad))

    def _init_weights(self):
        r = 0.5 / self.embedding_dim
        self.embeddings.weight.data.uniform_(-r, r)
        self.hs_weights.weight.data.uniform_(-r, r)

    def forward(self, center_words, context_words):
        h          = self.embeddings(center_words) # center word vectors
        path_rows  = self.path_tensor[context_words] # node indices
        signs_rows = self.signs_tensor[context_words] # branch signs
        mask_rows  = self.mask_tensor[context_words] # valid path mask
        v_out      = self.hs_weights(path_rows) # node weights
        scores     = torch.einsum('bd,bld->bl', h, v_out)  # dot product at each node
        loss       = (-torch.log(torch.sigmoid(signs_rows * scores) + 1e-10) * mask_rows).sum(dim=1).mean()
        return loss

    def get_word_embedding(self, word_idx):
        return self.embeddings.weight[word_idx].detach().cpu().numpy()

    def get_all_embeddings(self):
        return self.embeddings.weight.detach().cpu().numpy()
