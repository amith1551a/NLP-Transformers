# What I Learned Implementing the Transformer ("Attention is All You Need")

As a student, implementing the Transformer architecture from the seminal paper "Attention is All You Need" was a deeply educational experience. Here, I reflect on the key mathematical concepts and equations that I learned during this process.

---

## 1. Embedding and Positional Encoding

I learned that before any attention or transformation happens, each token in a sequence is mapped to a dense vector using an embedding layer:

- **Word Embedding:**  
  $\mathbf{e}_i = \text{Embedding}(x_i)$
- **Positional Embedding:**  
  Since the Transformer has no recurrence or convolution, I realized the importance of encoding the position of each token:
  $\mathbf{p}_i = \text{PositionalEmbedding}(i)$
- **Combined Input:**  
  The input to the model is the sum of these two:
  $\mathbf{z}_i^0 = \mathbf{e}_i + \mathbf{p}_i$

---

## 2. Self-Attention Mechanism

One of the most fascinating parts was understanding self-attention. For each input vector, I learned to compute queries, keys, and values:

- **Linear Projections:**  
  $\mathbf{q}_i = \mathbf{x}_i W^Q,\quad \mathbf{k}_i = \mathbf{x}_i W^K,\quad \mathbf{v}_i = \mathbf{x}_i W^V$
- **Scaled Dot-Product Attention:**  
  The attention weights are computed as:


  ![Attention Equation](https://latex.codecogs.com/png.image?\dpi{150}&space;\color{White}\alpha_{ij}=\frac{\exp\left(\frac{\mathbf{q}_i\cdot\mathbf{k}_j}{\sqrt{d_k}}\right)}{\sum_{l=1}^n\exp\left(\frac{\mathbf{q}_i\cdot\mathbf{k}_l}{\sqrt{d_k}}\right)})
  
  ![Output Equation](https://latex.codecogs.com/png.image?\dpi{150}&space;\color{White}\text{Attention}(\mathbf{q}_i,K,V)=\sum_{j=1}^n\alpha_{ij}\mathbf{v}_j)
  
  This allows each token to **attend to every other token** in the sequence.

---

## 3. Multi-Head Attention

I discovered that instead of using a single attention mechanism, the Transformer uses multiple heads to capture different types of relationships:

$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, ..., \text{head}_h) W^O$
where each head is:
$\text{head}_i = \text{Attention}(Q W_i^Q, K W_i^K, V W_i^V)$
This parallelism was a key insight for me.

---

## 4. Position-wise Feed-Forward Networks

After attention, I learned that each position in the sequence is passed through the same feed-forward network:

$\text{FFN}(x) = \max(0, x W_1 + b_1) W_2 + b_2$
This helps the model to further process the attended information independently for each position.

---

## 5. Add & Norm (Residual Connections and Layer Normalization)

I realized the importance of stability and gradient flow in deep networks. Each sub-layer is wrapped with a residual connection and layer normalization:

$\mathbf{y} = \text{LayerNorm}(x + \text{Sublayer}(x))$
This design choice made training much more effective.

---

## 6. Masking

I learned about two types of masks:
- **Padding Mask:**  
  To ignore padded tokens in the input.
- **Look-Ahead Mask:**  
  In the decoder, to prevent attending to future tokens during training (essential for autoregressive generation).

---

## 7. Encoder-Decoder Attention

In the decoder, I implemented a mechanism to allow the decoder to attend to the encoder's outputs:

$\text{Attention}(Q_{\text{decoder}}, K_{\text{encoder}}, V_{\text{encoder}})$
This is what enables the model to condition its output on the input sequence.

---

## 8. Output Layer

Finally, I learned that the decoder's output is projected to the vocabulary size and passed through a softmax to produce probabilities for the next word:

$P(\text{word}_t | \text{context}) = \text{Softmax}(x W^T + b)$

---

## Final Thoughts

Implementing the Transformer from scratch gave me a much deeper view and power of the architecture. The mathematical foundations especially self-attention and multi-head attention were challenging but rewarding to understand. I now feel much more confident in both the theory and practice of modern deep learning for sequence modeling.

---

## References

- Vaswani, A., et al. (2017). [Attention is All You Need](https://arxiv.org/abs/1706.03762)
- 3Blue1Brown [Visual Representation](https://youtu.be/eMlx5fFNoYc?si=-aPtHXlfz2Patz7g)
