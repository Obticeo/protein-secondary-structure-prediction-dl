# Protein Secondary Structure Prediction

## Overview

This project uses deep learning to predict the secondary structure of a protein from its amino acid sequence.

A protein is made up of amino acids arranged in a specific order. Different regions of the sequence form different structural patterns, such as alpha helices, beta sheets, and coils.

The goal of this project is to predict the structural label of **each amino acid** in a given protein sequence.

The project was implemented using **Python, PyTorch, and PyTorch Lightning**.

## Objective

Predict protein secondary structures at two levels:

### 8-Class Classification (SST8)

Each amino acid is assigned one of eight structural labels:

| Label | Description |
|---|---|
| H | Alpha helix |
| G | 3-10 helix |
| I | Pi helix |
| E | Extended beta strand |
| B | Beta bridge |
| T | Turn |
| S | Bend |
| C | Coil |

### 3-Class Classification (SST3)

The eight structural classes are grouped into three broader categories:

| Label | Description |
|---|---|
| H | Helix |
| E | Extended strand / sheet |
| C | Coil |

The model predicts SST8 directly, and the corresponding SST3 prediction can be obtained by mapping the eight classes into three groups.

## 1. Dataset Exploration and Analysis

The project uses the `sep-25-dl-gen-ai-nppe-2` dataset from Kaggle.

The dataset contains:

- `train.csv`: Protein sequences and their corresponding SST8 and SST3 labels.
- `test.csv`: Protein sequences for which structural predictions are required.

Exploratory data analysis was performed to understand the dataset before training. This included:

- Checking the number of protein sequences and missing values.
- Studying the distribution of protein sequence lengths.
- Analysing the frequency of each SST8 and SST3 class.
- Examining common transitions between consecutive structural labels.
- Calculating the proportion of helix, sheet, and coil regions in sequences.

This helped identify differences in sequence lengths and class distributions.

## 2. Data Preprocessing

Protein sequences are made up of amino acid characters, so they are converted into numerical representations before being passed to neural networks.

### Amino Acid Encoding

A vocabulary maps each amino acid character to an integer:

- Each amino acid gets a unique index.
- A special padding index (`0`) is used for shorter sequences.
- Unknown characters are mapped to a fallback token.

### Handling Variable-Length Sequences

Protein sequences have different lengths, so custom PyTorch Dataset and DataLoader components are used. The preprocessing pipeline includes:

1. Converting amino acid sequences into integer tensors.
2. Converting SST8 and SST3 labels into numerical values.
3. Padding sequences within each batch to a common length.
4. Keeping the original sequence lengths for later processing.
5. Using packed sequences in recurrent models to avoid processing unnecessary padded positions.

The dataset is divided into training and validation sets using an 80:20 split.

## 3. Baseline Models: BiRNN and BiLSTM

Bidirectional recurrent neural networks were used as baseline models to assess how well sequential models capture relationships between amino acids.

### BiRNN

The Bidirectional RNN processes the sequence in both forward and backward directions. Its architecture consists of:

1. Amino acid embedding layer.
2. Bidirectional RNN.
3. Dropout layer.
4. Separate fully connected heads for SST8 and SST3 predictions.

### BiLSTM

A Bidirectional LSTM was also implemented by replacing the standard RNN with an LSTM layer. LSTMs help capture longer-range dependencies in sequences through their internal memory mechanisms.

Both baseline architectures predict SST8 and SST3 simultaneously.

## 4. TCN + BiLSTM + Multi-Head Attention

This architecture combines temporal convolution, recurrent layers, and attention to capture different types of sequence information. It contains:

1. **Embedding layer:** Converts amino acid indices into dense representations.
2. **Temporal Convolution Network (TCN):** Uses dilated convolutions to capture patterns across different sequence ranges.
3. **Bidirectional LSTM:** Learns long-range relationships between amino acids.
4. **Multi-Head Self-Attention:** Allows the model to focus on important positions and their relationships across the sequence.
5. **Classification heads:** Predict SST8 and SST3 labels.

Residual connections in the temporal convolution blocks help preserve information as features pass through the network.

## 5. Weighted CRNN Architecture

The CRNN combines convolutional layers, a BiLSTM, and multi-head attention to learn local sequence patterns as well as long-range dependencies.

### Architecture

**Embedding → CNN → BiLSTM → Multi-Head Attention → Classification**

- **Embedding:** Learns representations of amino acids.
- **CNN:** Extracts local patterns from the sequence.
- **BiLSTM:** Captures dependencies in both directions.
- **Multi-Head Attention:** Learns relationships between different sequence positions.
- **Classification head:** Produces SST8 predictions.

### Handling Class Imbalance

To address differences in class frequency, the experiments included:

- Class-weighted Cross-Entropy Loss.
- Label smoothing.
- Dropout for regularisation.
- Different learning-rate schedules.

The SST3 labels are generated by mapping the SST8 predictions into their corresponding broader categories.

## 6. Stable CRNN (V3)

The CRNN was further refined to improve training stability and handle class imbalance more carefully. Changes included:

- Larger convolutional kernels to capture broader local patterns.
- Batch Normalisation to stabilise feature distributions.
- Mish activation functions.
- Increased dropout to reduce overfitting.
- Class weights calculated from the training label distribution.
- AdamW optimisation with OneCycleLR scheduling.
- Gradient clipping during training.

The model uses a deeper BiLSTM followed by multi-head attention to capture both local and long-range sequence information.

## 7. Biological Feature-Enhanced CRNN

Biological properties of amino acids were incorporated alongside learned representations.

### Biological Features

Each amino acid is represented using four additional properties:

- Hydrophobicity
- Charge
- Molecular weight
- Isoelectric point

These values are normalised and stored in a fixed embedding table.

### Model Architecture

**Learned Embedding + Biological Features → CNN → BiLSTM → Multi-Head Attention → Classification**

The learned embedding captures patterns from the training data, while the biological features provide additional information about the chemical properties of amino acids. Both representations are concatenated before being passed through the CNN and recurrent layers.

## 8. Ensemble Learning

The ensemble approach uses multiple instances of the biological feature-enhanced CRNN. Each model is trained with a different random seed, resulting in different initial weights and training behaviour.

### Ensemble Inference

1. Load the trained CRNN checkpoints.
2. Run inference on the test sequences using each model.
3. Collect the probability distributions for every amino acid position.
4. Average the probabilities across all models.
5. Select the class with the highest average probability.
6. Convert SST8 predictions into SST3 predictions.

Averaging probabilities combines predictions from different models rather than relying on only one model.

## 9. Training and Experiment Tracking

The models were implemented using **PyTorch and PyTorch Lightning**. The training setup included:

- Adam and AdamW optimisers.
- Cosine Annealing and OneCycle learning-rate schedulers.
- Cross-Entropy Loss.
- Class-weighted loss for imbalanced classes.
- Label smoothing.
- Dropout and Batch Normalisation.
- Gradient clipping.
- Mixed-precision training.
- Model checkpointing based on validation performance.

### Experiment Tracking

Trackio was used to monitor training experiments. Tracked metrics included:

- Training loss.
- Validation loss.
- SST8 Macro-F1.
- SST3 Macro-F1.
- Combined validation score (harmonic mean of the two F1 scores).

This helped monitor model behaviour and compare different architectures and training configurations.

## 10. Final Inference and Submission

The final inference pipeline uses the trained biological feature-enhanced CRNN ensemble. For each test sequence, it:

1. Converts the amino acid sequence into numerical indices.
2. Loads the trained model checkpoints.
3. Generates class probabilities for each amino acid position.
4. Averages probabilities across the ensemble.
5. Generates SST8 predictions.
6. Maps SST8 predictions to SST3.
7. Saves the predictions alongside the original sequence IDs.

The final predictions are saved in `submission.csv` with the following columns:

| Column | Description |
|---|---|
| id | Protein sequence ID |
| sst8 | Predicted 8-class secondary structure |
| sst3 | Predicted 3-class secondary structure |

The predictions are merged with the original test IDs to preserve the required submission order.

## Technologies Used

| Category | Technologies |
|---|---|
| Language | Python |
| Deep Learning | PyTorch |
| Training Framework | PyTorch Lightning |
| Neural Network Models | BiRNN, BiLSTM, TCN, CRNN |
| Attention | Multi-Head Self-Attention |
| Metrics | TorchMetrics |
| Experiment Tracking | Trackio |
| Data Processing | NumPy, Pandas |
| Dataset and Model Management | Kaggle, KaggleHub |

## Key Takeaways

Through this project, I gained practical experience in:

- Building sequence-classification pipelines using PyTorch.
- Working with variable-length protein sequences.
- Implementing recurrent neural networks and convolutional architectures.
- Combining CNNs, BiLSTMs, and attention mechanisms.
- Handling class imbalance using weighted loss functions.
- Incorporating domain-specific biological features into neural networks.
- Building ensemble models using multiple checkpoints.
- Tracking and comparing experiments using Trackio.
- Developing an end-to-end prediction pipeline for protein secondary structure.
