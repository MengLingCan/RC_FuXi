# FuXi-alpha encoder adapted to the ReChorus 2.0 SequentialModel interface.
# Sources and intentional protocol changes: README.md.

import math

import torch
from torch import nn
from torch.nn import functional as F

from models.BaseModel import SequentialModel
from models.sequential.fuxi_layers import FuXiBlock


class FuXi(SequentialModel):
    reader = 'SeqReader'
    runner = 'BaseRunner'
    extra_log_args = ['emb_size', 'num_layers', 'num_heads', 'attention_dim',
                      'linear_dim', 'history_max', 'dropout', 'ffn_multiply',
                      'score_scale']

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--emb_size', type=int, default=50)
        parser.add_argument('--num_layers', type=int, default=2)
        parser.add_argument('--num_heads', type=int, default=1)
        parser.add_argument('--attention_dim', type=int, default=50,
                            help='Q/K dimension per head.')
        parser.add_argument('--linear_dim', type=int, default=50,
                            help='V dimension per head.')
        parser.add_argument('--ffn_multiply', type=float, default=1.0)
        parser.add_argument('--score_scale', type=float, default=1.0,
                            help='Positive multiplier for BPR logits only.')
        parser = SequentialModel.parse_model_args(parser)
        parser.set_defaults(history_max=200, dropout=0.2)
        return parser

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        for name in ('emb_size', 'num_layers', 'num_heads', 'attention_dim',
                     'linear_dim', 'history_max'):
            if getattr(args, name) <= 0:
                raise ValueError('{} must be positive for FuXi'.format(name))
        if not 0 <= args.dropout < 1:
            raise ValueError('dropout must be in [0, 1)')
        if args.ffn_multiply <= 0 or int(args.emb_size * args.ffn_multiply) < 1:
            raise ValueError('ffn_multiply must give a positive hidden size')
        if args.num_neg < 1:
            raise ValueError('RC BPR loss requires num_neg >= 1')
        if not math.isfinite(args.score_scale) or args.score_scale <= 0:
            raise ValueError('score_scale must be finite and positive')
        self.score_scale = args.score_scale
        self.emb_size = args.emb_size
        self.item_embeddings = nn.Embedding(self.item_num, args.emb_size, padding_idx=0)
        self.position_embeddings = nn.Embedding(args.history_max, args.emb_size)
        self.input_dropout = nn.Dropout(args.dropout)
        self.blocks = nn.ModuleList([
            FuXiBlock(args.emb_size, args.num_heads, args.attention_dim,
                      args.linear_dim, args.history_max, args.dropout,
                      args.ffn_multiply)
            for _ in range(args.num_layers)
        ])
        # Explicit local initialization; do not recursively overwrite the
        # reference-style UVQK / channel / FFN initialization in each block.
        nn.init.normal_(self.item_embeddings.weight, std=0.02)
        nn.init.normal_(self.position_embeddings.weight, std=math.sqrt(1 / args.emb_size))
        with torch.no_grad():
            self.item_embeddings.weight[0].zero_()

    def forward(self, feed_dict):
        history = feed_dict['history_items'].long()
        lengths = feed_dict['lengths'].long()
        timestamps = feed_dict['history_times']
        candidates = feed_dict['item_id'].long()
        b, n = history.shape
        if n == 0 or n > self.history_max:
            raise ValueError('FuXi expects 1 <= sequence width <= history_max')
        positions = torch.arange(n, device=history.device)
        valid = (positions[None, :] < lengths[:, None]) & (history != 0)
        # Raw history embeddings follow the reference input preprocessor;
        # normalization is applied only to output user/candidate embeddings.
        x = self.item_embeddings(history)
        x = x * math.sqrt(self.emb_size) + self.position_embeddings(positions)[None, :, :]
        x = self.input_dropout(x) * valid.unsqueeze(-1).to(x.dtype)
        for block in self.blocks:
            x = block(x, timestamps, lengths, valid)
        user = x[torch.arange(b, device=x.device), lengths - 1]
        user = F.normalize(user, dim=-1, eps=1e-6)
        items = F.normalize(self.item_embeddings(candidates), dim=-1, eps=1e-6)
        return {'prediction': (user[:, None, :] * items).sum(dim=-1)}

    def loss(self, out_dict):
        # BaseRunner has already restored candidate order. Leave forward and
        # exported cosine scores unchanged and reuse RC's ranking objective.
        if self.score_scale != 1.0:
            out_dict = dict(out_dict, prediction=out_dict['prediction'] * self.score_scale)
        return super().loss(out_dict)
