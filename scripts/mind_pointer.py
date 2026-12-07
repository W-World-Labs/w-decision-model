"""Small conditional span head for the Mind feasibility experiment.

Start/end/null design follows the user-provided PRISM-U reference plan;
this implementation uses the shared causal backbone and three fixed fields.
"""
import torch
from torch import nn
from torch.nn import functional as F
from mind_paper import SCOPE_NAMES


class SpanPointer(nn.Module):
    def __init__(self, hidden_size, fields=3, width=128):
        super().__init__()
        self.token = nn.Linear(hidden_size, width)
        self.context = nn.Linear(hidden_size, width)
        self.field = nn.Embedding(fields, width)
        self.scope = nn.Embedding(len(SCOPE_NAMES), width)
        nn.init.zeros_(self.scope.weight)
        self.end_query = nn.Linear(width*2, width)
        self.null = nn.Linear(width, 1)
        self.width = width

    def forward(self, hidden, mask, starts=None,scope_ids=None):
        # fp32 head and logits, even with a bf16 backbone/autocast context.
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            hidden = hidden.float()
            tokens = self.token(hidden)
            last = mask.long().sum(-1)-1  # source batches are right padded
            pooled = hidden[torch.arange(hidden.size(0), device=hidden.device), last]
            if scope_ids is None:scope_ids=torch.zeros(hidden.size(0),dtype=torch.long,device=hidden.device)
            queries = torch.tanh(self.context(pooled)[:, None] + self.field.weight[None]+self.scope(scope_ids)[:,None])
            begin = torch.einsum('bfd,btd->bft', queries, tokens)/self.width**.5
            begin = begin.masked_fill(~mask[:, None], -1e4)
            selected = begin.argmax(-1) if starts is None else starts.clamp(min=0)
            token_at_start = tokens[torch.arange(tokens.size(0), device=tokens.device)[:, None], selected]
            finish = torch.einsum('bfd,btd->bft', self.end_query(torch.cat((queries, token_at_start), -1)), tokens)/self.width**.5
            positions = torch.arange(tokens.size(1), device=tokens.device)
            finish = finish.masked_fill((~mask[:, None]) | (positions[None,None] < selected[:,:,None]), -1e4)
            return begin, finish, self.null(queries).squeeze(-1)


def pointer_loss(outputs, starts, ends, present, null_weight=1.0,supervised=None):
    begin, finish, null = outputs
    if supervised is None:supervised=torch.ones_like(present)
    loss = null_weight * (F.binary_cross_entropy_with_logits(null, (~present).float(),reduction='none')*supervised).sum()/supervised.sum().clamp(min=1)
    present=present&supervised
    if present.any():
        loss = loss + .5*(F.cross_entropy(begin[present], starts[present]) + F.cross_entropy(finish[present], ends[present]))
    return loss
