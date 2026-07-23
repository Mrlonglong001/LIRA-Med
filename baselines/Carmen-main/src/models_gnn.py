"""Carmen's non-transitive DDI message-dispelling encoder."""

import torch
import torch.nn.functional as F


class GATConv(torch.nn.Module):
    def __init__(
        self,
        emb_dim,
        p_or_m,
        device,
        heads=2,
        negative_slope=0.2,
        aggr="add",
        input_layer=False,
    ):
        super().__init__()
        self.emb_dim = emb_dim
        self.heads = heads
        self.negative_slope = negative_slope
        self.weight_linear = torch.nn.Linear(emb_dim, heads * emb_dim)
        self.att = torch.nn.Parameter(torch.empty(1, heads, emb_dim))
        self.plus_or_minus = p_or_m
        self.bias = torch.nn.Parameter(torch.empty(emb_dim))
        self.node_embeddings = None
        self.input_layer = input_layer
        if input_layer:
            self.input_node_embeddings = torch.nn.Embedding(2, emb_dim)
            torch.nn.init.xavier_uniform_(self.input_node_embeddings.weight.data)
        self.reset_parameters()

    def reset_parameters(self):
        torch.nn.init.xavier_uniform_(self.att)
        torch.nn.init.zeros_(self.bias)

    def forward(self, x, edge_index):
        num_nodes = x.size(0)
        loops = torch.arange(num_nodes, device=edge_index.device)
        self_loops = torch.stack([loops, loops], dim=0)
        edge_index = torch.cat([edge_index, self_loops], dim=1)
        if self.input_layer:
            x = self.input_node_embeddings(x.to(torch.int64).view(-1))
        x = self.weight_linear(x).view(-1, self.heads, self.emb_dim)
        source, target = edge_index
        x_i = x[target]
        x_j = x[source]
        alpha = (x_j * self.att).sum(dim=-1)
        alpha = F.leaky_relu(alpha, self.negative_slope)

        # Preserve the upstream implementation's source-index softmax.
        normalized = torch.empty_like(alpha)
        for node in range(num_nodes):
            mask = source == node
            if torch.any(mask):
                normalized[mask] = torch.softmax(alpha[mask], dim=0)

        weighted_neighbor = x_j * normalized.unsqueeze(-1)
        if self.plus_or_minus == "minus":
            messages = x_i - weighted_neighbor
        elif self.plus_or_minus == "plus":
            messages = x_i + weighted_neighbor
        else:
            raise ValueError(f"Unknown DDI update mode: {self.plus_or_minus}")

        out = torch.zeros(
            num_nodes, self.heads, self.emb_dim, device=x.device, dtype=x.dtype
        )
        out.index_add_(0, target, messages)
        out = out.mean(dim=1) + self.bias
        self.node_embeddings = out
        return out


class GNN(torch.nn.Module):
    def __init__(
        self,
        p_or_m,
        device,
        num_layer,
        emb_dim,
        JK="last",
        drop_ratio=0,
        gnn_type="gat",
    ):
        super().__init__()
        if num_layer < 2:
            raise ValueError("Number of GNN layers must be greater than 1.")
        if gnn_type != "gat":
            raise ValueError("Carmen's selected DDI encoder requires gnn_type='gat'.")
        self.num_layer = num_layer
        self.drop_ratio = drop_ratio
        self.JK = JK
        self.gnns = torch.nn.ModuleList(
            [
                GATConv(
                    emb_dim,
                    p_or_m,
                    device,
                    input_layer=(layer == 0),
                )
                for layer in range(num_layer)
            ]
        )

    def forward(self, x, edge_index):
        h_list = [x]
        for layer, gnn in enumerate(self.gnns):
            h = gnn(h_list[layer], edge_index)
            if layer != self.num_layer - 1:
                h = F.relu(h)
            h = F.dropout(h, self.drop_ratio, training=self.training)
            h_list.append(h)

        if self.JK == "last":
            return h_list[-1]
        if self.JK == "sum":
            return torch.stack(h_list[1:], dim=0).sum(dim=0)
        if self.JK == "max":
            return torch.stack(h_list[1:], dim=0).max(dim=0).values
        raise ValueError(f"Unsupported JK mode: {self.JK}")
