# Compatibility shim for legacy baselines that import `from dnc import DNC`.
import torch
import torch.nn as nn


class _CompatMemory(nn.Module):
    def read(self, read_key, read_strengths, read_modes, hidden):
        return read_key, hidden


class DNC(nn.Module):
    def __init__(
        self,
        input_size,
        hidden_size,
        rnn_type="gru",
        num_layers=1,
        num_hidden_layers=1,
        nr_cells=16,
        cell_size=None,
        read_heads=1,
        batch_first=True,
        gpu_id=-1,
        independent_linears=False,
        **kwargs,
    ):
        super().__init__()
        self.nr_cells = nr_cells
        self.cell_size = cell_size or hidden_size
        self.batch_first = batch_first
        rnn_type = (rnn_type or "gru").lower()
        rnn_cls = nn.LSTM if rnn_type == "lstm" else nn.GRU
        self.rnn = rnn_cls(input_size, hidden_size, num_layers=num_layers, batch_first=batch_first)
        self.memories = nn.ModuleList([_CompatMemory()])

    def forward(self, x, state=None):
        h0 = None if state is None else state[0]
        out, h = self.rnn(x, h0)
        batch = x.size(0) if self.batch_first else x.size(1)
        memory = torch.zeros(batch, self.nr_cells, self.cell_size, device=x.device, dtype=x.dtype)
        read_vec = out[:, -1, :] if self.batch_first else out[-1, :, :]
        return out, (h, memory, read_vec)
