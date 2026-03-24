# Attention Residuals (Full AttnRes) Implementation in PyTorch

This repository contains a from-scratch PyTorch implementation of the **Attention Residuals** mechanism proposed by Moonshot AI (Kimi), integrated into a lightweight, NanoGPT-style Transformer.

This project was built to test replacing standard fixed residual connections ($h_l = h_{l-1} + f(h_{l-1})$) with a dynamic, depth-wise self-attention mechanism that routes historical activations.

## Implementation Details

The standard Transformer architecture was modified in three key ways to support Attention Residuals:

### 1. Replacing the Residual Stream with an Activation List
In a standard Transformer, the hidden state `x` is updated sequentially in-place. To enable depth-wise attention, the model must "look back" at all previous layer outputs.
* **Modification:** The forward pass initializes a `past_outputs` list starting with the token+position embeddings.
* **Flow:** Every sublayer (Self-Attention and Feed-Forward) takes this list, aggregates it into a single input tensor using the `FullAttnRes` module, performs its computation, and appends its new output back onto the `past_outputs` list.

### 2. The `FullAttnRes` Module (Depth-wise Routing)
This is the core aggregator that replaces the `+` in standard residuals.
* **Pseudo-Query:** Each layer uses a standalone, learned parameter `self.w` of shape `(d_model,)` as its query. 
* **Initialization:** The query `self.w` is strictly initialized to `torch.zeros()` to ensure training begins with a uniform average of all past layers, preventing early instability.
* **Mechanism:** The module stacks all `past_outputs` into a tensor `V`. It computes attention logits via `einsum` between the pseudo-query and the normalized past outputs, applies a softmax over the depth dimension, and returns the weighted sum.

### 3. `RMSNorm` on the Keys
Standard PreNorm architectures suffer from "PreNorm Dilution," where the magnitude of the hidden state grows linearly with depth. 
* **Modification:** If deeper, larger-magnitude layers were used directly as keys, they would mathematically dominate the softmax calculation. To prevent this, a custom `RMSNorm` module is applied *only* to the keys (`K = self.norm(V)`) inside the `FullAttnRes` block before computing the attention logits. 

## Code Structure

* `RMSNorm`: Custom normalizer for the depth-wise keys.
* `FullAttnRes`: The depth-wise attention aggregator.
* `Block`: Modified Transformer block containing two `FullAttnRes` modules (one before the Attention sublayer, one before the FeedForward sublayer).
* `BigramLanguageModel`: The top-level model, modified to pass the growing list of activations through the network and perform a final `FullAttnRes` aggregation before the language modeling head.

## Running the Code

The script is entirely self-contained and trains on the `tinyshakespeare` dataset.

```bash
# Ensure you have the dataset
wget [https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt)

# Run the training script
python train_attenRes.py