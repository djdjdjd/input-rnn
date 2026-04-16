from pathlib import Path

root_dir = Path(__file__).parent.parent
raw_data_dir = root_dir/'data'/'raw'
logs_dir = root_dir/'logs'
model_dir = root_dir/'model'
processed_data_dir = root_dir/'data'/'processed'
batch_size = 64
embedding_dim = 128
hidden_size = 256
learning_rate = 1e-3
epochs = 10
#切词长度
seq_len = 5