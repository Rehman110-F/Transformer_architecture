from Transformer import Transformer
import torch
import config

from Training import criterion
transformer_model = Transformer(
    config.src_vocab_size, 
    config.tgt_vocab_size,
    config.d_model,
    config.num_heads,
    config.num_layers,
    config.d_ff,
    config.max_length_seq,
    config.dropout
)

transformer_model.load_state_dict(torch.load("transformer_model.pth"))

transformer_model.eval()

# Generate random sample validation data
val_src_data = torch.randint(1, config.src_vocab_size, (64, config.max_length_seq))  # (batch_size, seq_length)
val_tgt_data = torch.randint(1, config.tgt_vocab_size, (64, config.max_length_seq))  # (batch_size, seq_length)

with torch.no_grad():

    val_output = transformer_model(val_src_data, val_tgt_data[:, :-1])
    val_loss = criterion(val_output.contiguous().view(-1, config.tgt_vocab_size), val_tgt_data[:, 1:].contiguous().view(-1))
    print(f"Validation Loss: {val_loss.item()}")