import random
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from .config import EOS_IDX, PAD_IDX, SOS_IDX

# modelo A: encoder BiLSTM + decoder LSTM con atencion de luong

class BiLSTMEncoder(nn.Module):
    def __init__(self, vocab_size, emb_dim, hid_dim, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD_IDX)
        self.lstm = nn.LSTM(emb_dim, hid_dim, batch_first=True, bidirectional=True)
        # pasa los estados finales fwd/bwd al tamano del decoder
        self.bridge_h = nn.Linear(2 * hid_dim, hid_dim)
        self.bridge_c = nn.Linear(2 * hid_dim, hid_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, src, src_len):
        emb = self.dropout(self.embedding(src))
        packed = pack_padded_sequence(emb, src_len.cpu(), batch_first=True, enforce_sorted=False)
        packed_out, (h, c) = self.lstm(packed)
        enc_out, _ = pad_packed_sequence(packed_out, batch_first=True,
                                         total_length=src.size(1))
        h0 = torch.tanh(self.bridge_h(torch.cat([h[0], h[1]], dim=-1))).unsqueeze(0)
        c0 = torch.tanh(self.bridge_c(torch.cat([c[0], c[1]], dim=-1))).unsqueeze(0)
        return enc_out, (h0, c0)


class LuongAttention(nn.Module):
    def __init__(self, enc_dim, dec_dim):
        super().__init__()
        self.W_a = nn.Linear(enc_dim, dec_dim, bias=False)

    def project_keys(self, enc_out):
        return self.W_a(enc_out)

    def forward(self, query, keys, values, src_mask):
        scores = torch.bmm(keys, query.unsqueeze(2)).squeeze(2).float()
        scores = scores.masked_fill(~src_mask, float("-inf"))
        alpha = torch.softmax(scores, dim=-1)
        context = torch.bmm(alpha.unsqueeze(1).to(values.dtype), values).squeeze(1)
        return context, alpha


class AttnLSTMDecoder(nn.Module):
    def __init__(self, vocab_size, emb_dim, hid_dim, enc_dim, dropout):
        super().__init__()
        self.hid_dim = hid_dim
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD_IDX)
        self.lstm = nn.LSTM(emb_dim + hid_dim, hid_dim, batch_first=True)  # input feeding
        self.attention = LuongAttention(enc_dim, hid_dim)
        self.W_c = nn.Linear(hid_dim + enc_dim, hid_dim)
        self.out = nn.Linear(hid_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def step(self, y_prev, state, attn_vec_prev, keys, enc_out, src_mask):
        emb = self.dropout(self.embedding(y_prev))
        rnn_in = torch.cat([emb, attn_vec_prev.to(emb.dtype)], dim=-1).unsqueeze(1)
        out, state = self.lstm(rnn_in, state)
        h_t = out.squeeze(1)
        context, alpha = self.attention(h_t, keys, enc_out, src_mask)
        attn_vec = torch.tanh(self.W_c(torch.cat([h_t, context.to(h_t.dtype)], dim=-1)))
        logits = self.out(self.dropout(attn_vec))
        return logits, state, attn_vec, alpha


class BiLSTMAttnSeq2Seq(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, emb_dim=256, hid_dim=512, dropout=0.3):
        super().__init__()
        self.encoder = BiLSTMEncoder(src_vocab_size, emb_dim, hid_dim, dropout)
        self.decoder = AttnLSTMDecoder(tgt_vocab_size, emb_dim, hid_dim, 2 * hid_dim, dropout)

    def _init_decoding(self, src, src_len):
        enc_out, state = self.encoder(src, src_len)
        src_mask = (src != PAD_IDX) & (src != EOS_IDX)
        keys = self.decoder.attention.project_keys(enc_out)
        attn_vec = enc_out.new_zeros(src.size(0), self.decoder.hid_dim)
        return enc_out, state, src_mask, keys, attn_vec

    def forward(self, src, src_len, tgt_in, teacher_forcing_ratio=1.0):
        enc_out, state, src_mask, keys, attn_vec = self._init_decoding(src, src_len)
        y = tgt_in[:, 0]
        outputs = []
        T = tgt_in.size(1)
        for t in range(T):
            logits, state, attn_vec, _ = self.decoder.step(y, state, attn_vec, keys, enc_out, src_mask)
            outputs.append(logits)
            if t + 1 < T:
                use_tf = teacher_forcing_ratio >= 1.0 or random.random() < teacher_forcing_ratio
                y = tgt_in[:, t + 1] if use_tf else logits.argmax(-1)
        return torch.stack(outputs, dim=1)

    # regresa tokens y pesos de atencion de cada paso
    @torch.no_grad()
    def greedy_decode(self, src, src_len, max_len=100):
        enc_out, state, src_mask, keys, attn_vec = self._init_decoding(src, src_len)
        B = src.size(0)
        y = torch.full((B,), SOS_IDX, dtype=torch.long, device=src.device)
        finished = torch.zeros(B, dtype=torch.bool, device=src.device)
        tokens, alphas = [], []
        for _ in range(max_len):
            logits, state, attn_vec, alpha = self.decoder.step(y, state, attn_vec, keys, enc_out, src_mask)
            y = logits.argmax(-1).masked_fill(finished, PAD_IDX)
            tokens.append(y)
            alphas.append(alpha)
            finished |= y == EOS_IDX
            if finished.all():
                break
        return torch.stack(tokens, dim=1), torch.stack(alphas, dim=1)
