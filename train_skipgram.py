"""
Train skip gram model on Text8.
"""

# Training configuration
EMBEDDING_DIM = 100 # Dimensionality of word vectors (e.g. 50, 100, 300, 600)
MAX_TOKENS    = 3_500_000 # Max tokens to train on; None = full 17M token corpus


import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import time

from data_loader import Text8Dataset
from huffman import build_huffman_tree
from skipgram import SkipGramModel, SkipGramDataset


def train_skipgram(
    vocab_size=30000,
    embedding_dim=100,
    window_size=10,
    batch_size=512,
    num_epochs=3,
    learning_rate=0.025,
    max_tokens=3_500_000,
    device='cuda' if torch.cuda.is_available() else 'cpu'
):
    print(f"Device: {device}  |  vocab={vocab_size}  dim={embedding_dim}  "
          f"window={window_size}  batch={batch_size}  epochs={num_epochs}  "
          f"lr={learning_rate}  tokens={max_tokens or 'full'}")

    # Load dataset and build Huffman tree for hierarchical softmax
    dataset = Text8Dataset(vocab_size=vocab_size, min_count=5, max_tokens=max_tokens) 
    codes, paths, num_internal = build_huffman_tree(dataset.word_counts, dataset.idx_to_word, dataset.get_vocab_size())

    train_dataset = SkipGramDataset(data=dataset.get_data(), window_size=window_size)
    train_loader  = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    print(f"Training pairs: {len(train_dataset):,}  |  Batches/epoch: {len(train_loader):,}")
    model = SkipGramModel(dataset.get_vocab_size(), embedding_dim, codes, paths, num_internal).to(device)
    
    # Scale LR by batch size: the paper uses simple SGD; scaling preserves the per parameter update magnitude when averaging loss over a mini-batch
    effective_lr = learning_rate * batch_size
    optimizer    = optim.SGD(model.parameters(), lr=effective_lr)
    total_steps  = len(train_loader) * num_epochs
    global_step = 0
    start_time  = time.time()

    for epoch in range(num_epochs):
        epoch_loss  = 0.0
        epoch_start = time.time()

        for batch_idx, (center, context) in enumerate(train_loader):
            # Linear lr decay toward zero over all training steps
            progress   = global_step / total_steps
            current_lr = max(effective_lr * (1.0 - progress), effective_lr * 0.0001)

            for pg in optimizer.param_groups:
                pg['lr'] = current_lr

            loss = model(center.to(device), context.to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss  += loss.item()
            global_step += 1

            if (batch_idx + 1) % 500 == 0 or (batch_idx + 1) == len(train_loader):
                print(f"Epoch [{epoch+1}/{num_epochs}]  "
                      f"Batch [{batch_idx+1}/{len(train_loader)}]  "
                      f"Loss: {loss.item()/batch_size:.4f}  "
                      f"LR: {current_lr/batch_size:.6f}  "
                      f"Time: {time.time()-start_time:.1f}s")
 
        print(f"Epoch {epoch+1} done in {time.time()-epoch_start:.1f}s  "
              f"Avg loss: {epoch_loss/len(train_loader)/batch_size:.4f}")

    total_time = time.time() - start_time
    print(f"Training complete: {total_time:.1f}s ({total_time/60:.1f} min)")
    return model, dataset, total_time

def main():
    import sys
    import os
    if len(sys.argv) < 2: 
        print("Usage: python train_skipgram.py <output_file.pt>")
        sys.exit(1)
    output_path = os.path.join('models', sys.argv[1])
    os.makedirs('models', exist_ok=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    model, dataset, total_time = train_skipgram(embedding_dim=EMBEDDING_DIM, max_tokens=MAX_TOKENS, device=device)

    # Save model weights, vocabulary, and Huffman buffers needed for eval
    torch.save({
        'model_state_dict': model.state_dict(),
        'vocab_size':       dataset.get_vocab_size(),
        'embedding_dim':    model.embedding_dim,
        'word_to_idx':      dataset.word_to_idx,
        'idx_to_word':      dataset.idx_to_word,
        'word_counts':      dataset.word_counts,
        'model_type':       'skipgram',
        'num_tokens':       len(dataset.get_data()),
        'training_time':    total_time,
        'path_tensor':      model.path_tensor,   # saved to avoid Huffman rebuild mismatch at eval time
        'signs_tensor':     model.signs_tensor,
        'mask_tensor':      model.mask_tensor,
    }, output_path)
    print(f"Model saved to {output_path}")


if __name__ == "__main__":
    main()
