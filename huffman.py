"""
Huffman tree construction for hierarchical softmax.
"""

import heapq


def build_huffman_tree(word_counts, idx_to_word, vocab_size):
    """
    Build a Huffman tree from word frequencies and assign binary codes.
    """
    class _Node:
        def __init__(self, word_idx, freq):
            self.word_idx = word_idx
            self.freq = freq
            self.left = None
            self.right = None

    # Initialize heap with one leaf node per vocabulary word
    heap = []
    for idx in range(vocab_size):
        word = idx_to_word[idx]
        freq = word_counts.get(word, 1)
        node = _Node(word_idx=idx, freq=freq)
        heapq.heappush(heap, (freq, id(node), node))  # id(node) breaks ties in a determined way

    # Greedily merge the two lowest frequency nodes until one root remains (basic huffman algo)
    internal_counter = [0]
    while len(heap) > 1:
        freq1, _, left  = heapq.heappop(heap)
        freq2, _, right = heapq.heappop(heap)
        parent = _Node(word_idx=None, freq=freq1 + freq2)
        parent.left  = left
        parent.right = right
        parent._internal_id = internal_counter[0]
        internal_counter[0] += 1
        heapq.heappush(heap, (parent.freq, id(parent), parent))

    root = heap[0][2]
    num_internal = internal_counter[0]

    codes = [None] * vocab_size
    paths = [None] * vocab_size

    def assign_codes(node, code, path):
        if node is None:
            return
        if node.word_idx is not None:
            codes[node.word_idx] = code[:]
            paths[node.word_idx] = path[:]
        else:
            node_id = node._internal_id
            assign_codes(node.left,  code + [0], path + [node_id])
            assign_codes(node.right, code + [1], path + [node_id])

    assign_codes(root, [], [])
    return codes, paths, num_internal
