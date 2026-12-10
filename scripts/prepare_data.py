"""Prepare Q, K, V and the NumPy reference output O_ref for the CUDA benchmark.

Downloads the English-Spanish Anki sentence pairs, tokenizes one batch,
projects a single attention head (N=4096, d_k=128) and writes
Q.bin, K.bin, V.bin, O_ref.bin (float32, row-major) to the working directory.
"""

import os
import re
import string
import random
import urllib.request
import zipfile
import tensorflow as tf
from tensorflow.keras import layers

# Hardware Check
print("TensorFlow Version:", tf.__version__)
physical_devices = tf.config.list_physical_devices('GPU')
if physical_devices:
    print(f"GPU Found: {physical_devices[0].name}")
else:
    print("No GPU found. Code will run on CPU.")
print("-" * 50)

# Download and Extract
dataset_url = "http://storage.googleapis.com/download.tensorflow.org/data/spa-eng.zip"
zip_path = "spa-eng.zip"
text_file = os.path.join("spa-eng", "spa.txt")

if not os.path.exists(text_file):
    print("Downloading dataset...")
    urllib.request.urlretrieve(dataset_url, zip_path)
    print("Extracting dataset...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(".")

# Display the raw state of the data
print("\n--- RAW DATA CONTENT (First 5 lines) ---")
with open(text_file, encoding='utf-8') as f:
    for _ in range(10):
        print(repr(f.readline().strip()))

# Parse the Text File
with open(text_file, encoding='utf-8') as f:
    lines = f.read().split("\n")[:-1]

text_pairs = []
for line in lines:
    english, spanish = line.split("\t")
    # Prepend [start] and append [end] to the target sequence
    spanish = "[start] " + spanish + " [end]"
    text_pairs.append((english, spanish))

# Display the parsed state of the data
print("\n--- PARSED DATA CONTENT (First 3 pairs) ---")
for i in range(10):
    print(f"Pair {i+1}: {text_pairs[i]}")

# Shuffle and Split Data
random.seed(42) # Set seed for reproducibility
random.shuffle(text_pairs)

num_val_samples = int(0.15 * len(text_pairs))
num_train_samples = len(text_pairs) - 2 * num_val_samples

train_pairs = text_pairs[:num_train_samples]
val_pairs = text_pairs[num_train_samples:num_train_samples + num_val_samples]
test_pairs = text_pairs[num_train_samples + num_val_samples:]

# Display the partitioned state
print("\n--- SPLIT DATA CONTENT ---")
print(f"Training pairs:   {len(train_pairs)}")
print(f"Validation pairs: {len(val_pairs)}")
print(f"Test pairs:       {len(test_pairs)}")
print(f"\nSample Training Pair: {train_pairs[0]}")

# Custom standardization for Spanish
strip_chars = string.punctuation + "¿"
strip_chars = strip_chars.replace("[", "")
strip_chars = strip_chars.replace("]", "")

@tf.keras.utils.register_keras_serializable()
def custom_standardization(input_string):
    lowercase = tf.strings.lower(input_string)
    return tf.strings.regex_replace(
        lowercase, f"[{re.escape(strip_chars)}]", "")

vocab_size = 15000
sequence_length = 4096

source_vectorization = layers.TextVectorization(
    max_tokens=vocab_size,
    output_mode="int",
    output_sequence_length=sequence_length,
)

target_vectorization = layers.TextVectorization(
    max_tokens=vocab_size,
    output_mode="int",
    output_sequence_length=sequence_length + 1,
    standardize=custom_standardization,
)

print("Adapting vectorization layers...")
train_english_texts = [pair[0] for pair in train_pairs]
train_spanish_texts = [pair[1] for pair in train_pairs]

source_vectorization.adapt(train_english_texts)
target_vectorization.adapt(train_spanish_texts)

# Display the vectorized state of a single pair
print("\n--- VECTORIZED DATA CONTENT (Single Example) ---")
sample_eng, sample_spa = train_pairs[0]
print(f"Original English: {sample_eng}")
print(f"Vectorized English:\n{source_vectorization(sample_eng)}\n")
print(f"Original Spanish: {sample_spa}")
print(f"Vectorized Spanish:\n{target_vectorization(sample_spa)}")

batch_size = 8

def format_dataset(eng, spa):
    eng = source_vectorization(eng)
    spa = target_vectorization(spa)
    return ({
        "encoder_inputs": eng,
        "decoder_inputs": spa[:, :-1], # Input sentence minus the last token
    }, spa[:, 1:])                     # Target sentence offset by one step ahead

def make_dataset(pairs):
    eng_texts, spa_texts = zip(*pairs)
    eng_texts = list(eng_texts)
    spa_texts = list(spa_texts)

    dataset = tf.data.Dataset.from_tensor_slices((eng_texts, spa_texts))
    dataset = dataset.batch(batch_size)
    dataset = dataset.map(format_dataset, num_parallel_calls=tf.data.AUTOTUNE)

    # Removed shuffle and prefetch, just cache the single batch
    return dataset.cache()

print("Building datasets...")
print(f"--- NOTE: OPTIMIZATION ACTIVE. Building ONLY ONE batch ({batch_size} pairs) to bypass bottlenecks. ---")

# SLICE THE PAIRS HERE: Only pass exactly 'batch_size' number of text pairs
train_ds = make_dataset(train_pairs[:batch_size])
val_ds = make_dataset(val_pairs[:batch_size])

# Display the final batched model-ready data
print("\n--- FINAL tf.data PIPELINE CONTENT (First Batch, First Sequence) ---")
for inputs, targets in train_ds.take(1):
    print(f"Encoder Inputs Shape: {inputs['encoder_inputs'].shape}")
    print(f"Encoder Inputs (1st seq): {inputs['encoder_inputs'][0]}\n")

    print(f"Decoder Inputs Shape: {inputs['decoder_inputs'].shape}")
    print(f"Decoder Inputs (1st seq): {inputs['decoder_inputs'][0]}\n")

    print(f"Targets Shape: {targets.shape}")
    print(f"Targets (1st seq):        {targets[0]}")

import numpy as np

print("==============================================================")
print(" DATASET CONVERSION & GOLDEN STANDARD PREPARATION")
print("==============================================================")

# Extract exactly one batch from the dataset
# Note: Assuming train_ds was rebuilt with sequence_length=2048 and batch_size=8
sample_inputs, sample_targets = next(iter(train_ds))
sample_batch = sample_inputs['encoder_inputs'].numpy()

N = sequence_length        # Sequence Length per prompt
B = batch_size             # Batch Size
d_model = 4096             # Total embedding dimension
num_heads = 32             # Number of parallel attention heads
d_k = d_model // num_heads  # 128

print(f"LLM Configuration: B = {B}, N = {N}, d_model = {d_model}, Heads = {num_heads}, Head Dim (d_k) = {d_k}")

# --- DISPLAY DATA TRANSFORMATION ---
print("\n--- DATA STATE: BATCH EXTRACTION ---")
print(f"Sample Batch Shape: {sample_batch.shape}  <- (Batch, Sequence Length)")

# Fixed seed for reproducible matrix weights
np.random.seed(42)

# Generate mock continuous embeddings
E = np.random.randn(vocab_size, d_model).astype(np.float32)

# 1. Isolate Batch 0 early -> Shape: (N, d_model)
X_emb_batch0 = E[sample_batch[0]]

# 2. Generate Full Projection Weights (Fast, only takes ~200MB of RAM)
W_q_full = np.random.randn(d_model, d_model).astype(np.float32) / np.sqrt(d_model)
W_k_full = np.random.randn(d_model, d_model).astype(np.float32) / np.sqrt(d_model)
W_v_full = np.random.randn(d_model, d_model).astype(np.float32) / np.sqrt(d_model)

# 3. SLICE BEFORE MULTIPLYING (The optimization step)
# Head 0 corresponds to the first d_k columns of the full weight matrix.
W_q_head0 = W_q_full[:, :d_k]  # Shape: (d_model, d_k)
W_k_head0 = W_k_full[:, :d_k]
W_v_head0 = W_v_full[:, :d_k]

# 4. Compute ONLY for Batch 0, Head 0 -> Shape: (N, d_k)
# We went from multiplying (16384 x 4096) @ (4096 x 4096)
# Down to multiplying      (2048 x 4096)  @ (4096 x 128)
Q = X_emb_batch0 @ W_q_head0
K = X_emb_batch0 @ W_k_head0
V = X_emb_batch0 @ W_v_head0

# --- DISPLAY DATA TRANSFORMATION ---
print("\n--- DATA STATE: OPTIMIZED SINGLE-HEAD EXTRACTION ---")
print(f"Isolated Batch 0 Embedding Shape: {X_emb_batch0.shape}")
print(f"Full W_q Matrix Shape:            {W_q_full.shape}")
print(f"Sliced W_q (Head 0) Shape:        {W_q_head0.shape}")
print("-" * 50)
print(f"Final 2D Q Shape:                 {Q.shape}")
print(f"Final 2D K Shape:                 {K.shape}")
print(f"Final 2D V Shape:                 {V.shape}")
print(f"\nSample of 2D Q matrix (token 0, first 5 dimensions):")
print(Q[0, :5])

# ==============================================================================
# OUNTING ZEROS IN Q, K, V
# ==============================================================================
print("\n==============================================================")
print(" ZERO COUNT ANALYSIS")
print("==============================================================")

# Count exact zeros
exact_zeros_Q = np.count_nonzero(Q == 0)
exact_zeros_K = np.count_nonzero(K == 0)
exact_zeros_V = np.count_nonzero(V == 0)

print("--- Exact Zeros ---")
print(f"Q (Shape: {Q.shape}, Total Elements: {Q.size}): {exact_zeros_Q}")
print(f"K (Shape: {K.shape}, Total Elements: {K.size}): {exact_zeros_K}")
print(f"V (Shape: {V.shape}, Total Elements: {V.size}): {exact_zeros_V}")

# Count near-zeros (useful for floating-point arithmetic)
tolerance = 1e-7
near_zeros_Q = np.sum(np.isclose(Q, 0, atol=tolerance))
near_zeros_K = np.sum(np.isclose(K, 0, atol=tolerance))
near_zeros_V = np.sum(np.isclose(V, 0, atol=tolerance))

print(f"\n--- Near-Zeros (Tolerance: {tolerance}) ---")
print(f"Q: {near_zeros_Q}")
print(f"K: {near_zeros_K}")
print(f"V: {near_zeros_V}")

print("Computing NumPy 'Golden Standard' Reference...")
# 1. QK^T
S = Q @ K.T
S_scaled = S / np.sqrt(d_k)
# 2. Safe Softmax
S_max = np.max(S_scaled, axis=1, keepdims=True)
P_unnorm = np.exp(S_scaled - S_max)
P = P_unnorm / np.sum(P_unnorm, axis=1, keepdims=True)
# 3. P * V
O_ref = P @ V

# --- DISPLAY DATA TRANSFORMATION ---
print("\n--- DATA STATE: AFTER ATTENTION COMPUTATION ---")
print(f"Attention Logits (S) Shape: {S.shape}")
print(f"Attention Probabilities (P) Shape: {P.shape}")
print(f"Final Output Context (O_ref) Shape: {O_ref.shape}")
print(f"\nSanity Check - Sum of probabilities for token 0: {np.sum(P[0, :]):.6f}")
print(f"Output for token 0 (first 5 dimensions):")
print(O_ref[0, :5])

# FIX: Force strict 32-bit floats before binary export
Q = Q.astype(np.float32)
K = K.astype(np.float32)
V = V.astype(np.float32)
O_ref = O_ref.astype(np.float32)

# Save everything to binary files for C++ consumption
Q.tofile("Q.bin")
K.tofile("K.bin")
V.tofile("V.bin")
O_ref.tofile("O_ref.bin")
print("Files saved successfully. (Q.bin, K.bin, V.bin, O_ref.bin)")

# --- DISPLAY DATA TRANSFORMATION ---
print("\n--- DATA STATE: BINARY EXPORT VERIFICATION ---")
print(f"Q exported as {Q.dtype}, Raw disk bytes: {Q.nbytes}")
print(f"K exported as {K.dtype}, Raw disk bytes: {K.nbytes}")
print(f"V exported as {V.dtype}, Raw disk bytes: {V.nbytes}")
print(f"O_ref exported as {O_ref.dtype}, Raw disk bytes: {O_ref.nbytes}")
