# Infix to Postfix Notation Converter

This project implements a neural network solution for translating mathematical expressions from infix notation (e.g., `(a + b) * c`) to postfix notation (e.g., `ab+c*`) using deep learning techniques.

The work was developed as part of a Deep Learning course assignment for graduate studies in Computer Science.

## Objective

The goal is to automatically convert mathematical formulae from human-readable infix notation to postfix (Reverse Polish Notation), which eliminates ambiguity and is more suitable for stack-based evaluation. The main challenge lies in learning the correct operator precedence and associativity rules without explicit programming of these rules.

### Problem Complexity

Infix expressions like `a + b * c` can be ambiguous:
- `(a + b) * c` → postfix: `ab+c*`  
- `a + (b * c)` → postfix: `abc*+`

The model must learn to disambiguate these cases and generate the correct postfix form.

## Approach

The solution uses a **Transformer encoder-decoder architecture** with the following characteristics:

- **Architecture**: Compact transformer with 2 encoder and 2 decoder layers
- **Parameters**: ~400K parameters
- **Vocabulary**: 16 tokens including operators (`+`, `-`, `*`, `/`), identifiers (`a`, `b`, `c`, `d`, `e`), parentheses, and special tokens
- **Maximum depth**: Expressions limited to syntactic depth of 3 levels

### Key Components

- **Encoder**: Processes infix expressions with multi-head self-attention
- **Decoder**: Generates postfix sequences autoregressively with masked self-attention and cross-attention
- **Positional encoding**: Handles sequence ordering information
- **Teacher forcing**: Used during training for faster convergence

### Training Strategy

- **Dataset**: 5,000 synthetically generated expressions for training, 1,000 for validation
- **Generation**: On-the-fly expression generation maintaining depth distribution
- **Optimization**: Adam optimizer with early stopping to prevent overfitting
- **Evaluation**: Autoregressive generation (no beam search allowed)

## Evaluation

The model is evaluated using **prefix accuracy**: the length of the initial matching prefix between predicted and ground truth sequences, normalized by the maximum sequence length. This metric is more informative than exact match and captures where the model begins to make errors.

**Evaluation Protocol**: 10 rounds of testing on 20 expressions each, reporting mean and standard deviation of prefix accuracy scores.

The notebook contains the complete implementation, including the transformer architecture, training process with loss/accuracy curves, and autoregressive decoding for inference.