# RLFD: Reinforcement Learning for Fraud Detection

This project implements a fraud detection system using a Reinforcement Learning (RL) approach, specifically a Deep Q-Network (DQN) with either an LSTM or Transformer backbone. It's designed to identify fraudulent transactions in a sequential manner.

## Project Structure

-   `rlfd/`: Contains the core Python modules for data loading, preprocessing, model architecture, and training/evaluation logic.
    -   `rlfd/data_loader.py`: Handles loading and initial cleaning of the transaction data.
    -   `rlfd/preprocessing.py`: Manages feature engineering, scaling, and window creation for sequential data.
    -   `rlfd/models.py`: Defines the DQN agent's neural network architectures (LSTM and Transformer).
    -   `rlfd/trainer.py`: Implements the DQN training loop, experience replay, and evaluation procedures.
    -   `rlfd/utils.py`: Utility functions, such as setting random seeds and saving results.
-   `scripts/`: Contains the main training script.
    -   `scripts/train.py`: The entry point for training and evaluating the RLFD model.
-   `config/`: Stores configuration files.
    -   `config/params.yaml`: Defines hyper-parameters and other settings for data, preprocessing, model, and training.
-   `data/`: Directory for raw and processed datasets.
    -   `data/creditcard/`: Contains the `creditcard.csv` dataset used for fraud detection.
-   `models/`: Directory to save trained model checkpoints.
-   `results_log.csv`: A CSV file to log experiment results.

## Setup and Installation

1.  **Clone the Repository (if not already done in Colab):
    ```bash
    git clone https://github.com/alpapanau/RLFD.git
    cd RLFD
    ```

2.  **Install Dependencies:**
    This project uses standard Python libraries. You can install them using pip:
    ```bash
    pip install -r requirements.txt
    ```
    (Note: A `requirements.txt` might need to be created if not already present, listing `pandas`, `numpy`, `scikit-learn`, `torch`, `pyyaml`, etc.)

## Usage

### Data Preparation

Ensure your `creditcard.csv` data is placed in the `data/creditcard/` directory. The `data/creditcard/` directory should be created first.

### Configuration

Review and modify `config/params.yaml` to adjust training parameters, model architecture choices (LSTM or Transformer), data paths, and other settings as needed.

### Training the Model

To start the training process, run the `train.py` script:

```bash
!python scripts/train.py
```

This script will:
1.  Load data from the configured path.
2.  Preprocess the data, create transaction windows, and split into train, validation, and test sets.
3.  Initialize the DQN agent (LSTM or Transformer based on `params.yaml`).
4.  Train the agent, evaluating its performance on the validation set periodically.
5.  Save the best performing model (based on validation recall for fraudulent class).
6.  Evaluate the final and best validation models on the test set.
7.  Log all results to `results_log.csv`.

## Results

After training, you can find the model evaluation metrics in `results_log.csv` and the best model checkpoint in `models/best_model.pth`.
