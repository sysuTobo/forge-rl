"""Ragged KV-cache rollout and full-sequence training forward."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .model import KVCache, Qwen3Model
from .ops import det, fast


@dataclass
class RolloutOutput:
    prompt_ids: torch.Tensor       # [B, P] padded
    prompt_lens: torch.Tensor      # [B]
    response_ids: torch.Tensor     # [B, R]
    response_lens: torch.Tensor    # [B]
    response_mask: torch.Tensor    # [B, R]
    rollout_logp: torch.Tensor     # [B, R]
    response_hidden: torch.Tensor | None = None  # [B, R, D], debug


class _DecodeGraph:
    """One captured det decode step (forward + lm_head), replayed per token.

    Only launch overhead changes: the captured kernels, arguments and data are
    exactly those of the eager step, so results stay bit-identical.
    """

    def __init__(self, engine: "Engine", b: int):
        dev = engine.device
        self.engine = engine
        self.tok = torch.zeros(b, dtype=torch.long, device=dev)
        self.pos = torch.zeros(b, dtype=torch.long, device=dev)
        self.pos32 = torch.zeros(b, dtype=torch.int32, device=dev)
        self.rows = torch.arange(b, device=dev)
        self.qs = self.rows.to(torch.int32)
        self.qc = torch.ones(b, dtype=torch.int32, device=dev)
        self.cache = engine._cache(b)
        self.h = None
        self.logits = None
        self.graph = None

    def _fwd(self):
        h = self.engine.model.forward_det(
            self.tok,
            self.rows,
            self.pos,
            self.qs,
            self.qc,
            self.pos32,
            self.cache,
            write=True,
            n_tiles=1,
        )
        return h, self.engine._lm_logits(h)

    def _set_inputs(self, tok: torch.Tensor, pos: torch.Tensor):
        self.tok.copy_(tok)
        self.pos.copy_(pos)
        self.pos32.copy_(pos)

    def capture(self, tok: torch.Tensor, pos: torch.Tensor):
        # warm up on a side stream (JIT, workspaces, allocator), then capture
        self._set_inputs(tok, pos)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                self._fwd()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.h, self.logits = self._fwd()

    def replay(self, tok: torch.Tensor, pos: torch.Tensor):
        self._set_inputs(tok, pos)
        self.graph.replay()
        return self.logits


class Engine:
    def __init__(
        self,
        model: Qwen3Model,
        mode: str,
        tmax: int,
        eos_ids,
        pad_id: int,
        device: torch.device,
        seed: int = 0,
        cuda_graph: bool = True,
    ):
        assert mode in ("fast", "det")
        self.model = model
        self.mode = mode
        self.tmax = tmax
        self.eos_ids = set(int(x) for x in eos_ids)
        self.pad_id = int(pad_id)
        self.device = device
        self.cache: KVCache | None = None
        self.cache_batch: int | None = None
        self.use_cuda_graph = cuda_graph and mode == "det"
        self.early_stop = True
        self._graphs: dict[int, _DecodeGraph] = {}
        self.generator = torch.Generator(device=device)
        self.generator.manual_seed(seed)

    # ------------------------------------------------------------------ cache
    def _cache(self, batch: int) -> KVCache:
        if self.cache is None or self.cache_batch != batch:
            self.cache = self.model.make_cache(batch, self.tmax, self.device)
            self.cache_batch = batch
        return self.cache

    # ------------------------------------------------------------------ sampling
    def _sample(self, logits, temperature: float, greedy: bool) -> torch.Tensor:
        if greedy or temperature <= 0:
            return logits.argmax(dim=-1)
        probs = torch.softmax(logits.float() / temperature, dim=-1)
        return torch.multinomial(probs, 1, generator=self.generator).squeeze(-1)

    # ------------------------------------------------------------------ rollout
    @torch.no_grad()
    def rollout(
        self,
        prompts,
        group_size: int,
        max_new: int,
        temperature: float = 1.0,
        greedy: bool = False,
        record_hidden: bool = False,
    ) -> RolloutOutput:
        b = len(prompts) * group_size
        expanded = [p for p in prompts for _ in range(group_size)]
        prompt_lens = torch.tensor([len(p) for p in expanded], dtype=torch.long, device=self.device)
        p_max = int(prompt_lens.max().item())
        prompt_ids = torch.full(
            (b, p_max), self.pad_id, dtype=torch.long, device=self.device
        )
        for i, ids in enumerate(expanded):
            prompt_ids[i, : len(ids)] = ids.to(self.device)

        response_ids = torch.full(
            (b, max_new), self.pad_id, dtype=torch.long, device=self.device
        )
        response_logp = torch.zeros((b, max_new), dtype=torch.float32, device=self.device)
        hidden_list = [] if record_hidden else None
        done = torch.zeros(b, dtype=torch.bool, device=self.device)
        cache = self._cache(b)

        # ---- prefill
        if self.mode == "fast":
            positions = torch.arange(p_max, device=self.device)[None, :].expand(b, p_max)
            hidden = self.model.forward_fast(
                prompt_ids, positions, seq_lens=prompt_lens, kv_cache=cache, write_pos=None
            )
            last = hidden[torch.arange(b, device=self.device), prompt_lens - 1]
        else:
            lens_list = prompt_lens.tolist()
            qs = torch.cumsum(prompt_lens, 0) - prompt_lens
            ids_packed = torch.cat([prompt_ids[i, :n] for i, n in enumerate(lens_list)])
            row_ids = torch.repeat_interleave(
                torch.arange(b, device=self.device), prompt_lens
            )
            pos_packed = torch.cat(
                [torch.arange(n, device=self.device) for n in lens_list]
            )
            qc = prompt_lens.to(torch.int32)
            zeros = torch.zeros(b, dtype=torch.int32, device=self.device)
            hidden = self.model.forward_det(
                ids_packed,
                row_ids,
                pos_packed,
                qs.to(torch.int32),
                qc,
                zeros,
                cache,
                write=True,
                n_tiles=(p_max + 15) // 16,
            )
            last = hidden[qs + prompt_lens - 1]

        logits = self._lm_logits(last)
        y = self._sample(logits, temperature, greedy)
        if record_hidden:
            hidden_list.append(last.detach())
        if self.mode == "fast":
            logp_all = fast.row_log_softmax(logits)
            lp = logp_all.gather(-1, y[:, None]).squeeze(-1)
        else:
            lp = det.selected_logp(logits, y)
        response_ids[:, 0] = y
        response_logp[:, 0] = lp
        eos_now = torch.zeros_like(y, dtype=torch.bool)
        for e in self.eos_ids:
            eos_now |= y == e
        done = done | eos_now

        # ---- decode
        dgraph = None
        if self.use_cuda_graph:
            dgraph = self._graphs.get(b)
            if dgraph is None or dgraph.cache is not cache:
                dgraph = _DecodeGraph(self, b)
                self._graphs[b] = dgraph
            if dgraph.graph is None:
                dgraph.capture(response_ids[:, 0], prompt_lens)
        for j in range(1, max_new):
            tok = response_ids[:, j - 1]
            pos = prompt_lens + (j - 1)
            if dgraph is not None:
                logits = dgraph.replay(tok, pos)
                last = dgraph.h
            elif self.mode == "fast":
                hidden = self.model.forward_fast(
                    tok[:, None], pos[:, None], seq_lens=None, kv_cache=cache, write_pos=pos
                )
                last = hidden[:, 0]
            else:
                rows = torch.arange(b, device=self.device)
                qs = rows.to(torch.int32)
                qc = torch.ones(b, dtype=torch.int32, device=self.device)
                hidden = self.model.forward_det(
                    tok,
                    rows,
                    pos,
                    qs,
                    qc,
                    pos.to(torch.int32),
                    cache,
                    write=True,
                    n_tiles=1,
                )
                last = hidden
            if dgraph is None:
                logits = self._lm_logits(last)
            y = self._sample(logits, temperature, greedy)
            if record_hidden:
                # graph replay reuses its output buffer, so keep a copy
                hidden_list.append(last.detach().clone())
            if self.mode == "fast":
                logp_all = fast.row_log_softmax(logits)
                lp = logp_all.gather(-1, y[:, None]).squeeze(-1)
            else:
                lp = det.selected_logp(logits, y)
            y = torch.where(done, torch.full_like(y, self.pad_id), y)
            lp = torch.where(done, torch.zeros_like(lp), lp)
            response_ids[:, j] = y
            response_logp[:, j] = lp
            eos_now = torch.zeros_like(y, dtype=torch.bool)
            for e in self.eos_ids:
                eos_now |= y == e
            done = done | eos_now
            # tokens after an EOS are masked out of the loss, so once every row
            # has stopped the remaining steps cannot change any consumed value
            if self.early_stop and j % 4 == 0 and bool(done.all()):
                break
        is_eos = torch.zeros_like(response_ids, dtype=torch.bool)
        for e in self.eos_ids:
            is_eos |= response_ids == e
        first = is_eos.float().argmax(dim=1)
        has = is_eos.any(dim=1)
        response_lens = torch.where(
            has,
            first + 1,
            torch.full_like(first, max_new),
        )
        response_mask = (
            torch.arange(max_new, device=self.device)[None, :] < response_lens[:, None]
        )
        response_logp = response_logp * response_mask
        return RolloutOutput(
            prompt_ids=prompt_ids,
            prompt_lens=prompt_lens,
            response_ids=response_ids,
            response_lens=response_lens,
            response_mask=response_mask,
            rollout_logp=response_logp,
            response_hidden=torch.stack(hidden_list, dim=1) if record_hidden else None,
        )

    # ------------------------------------------------------------------ training forward
    def training_forward(self, out: RolloutOutput, return_hidden: bool = False):
        """Logprob of each response token under the current weights, [B, R]."""
        b, r = out.response_ids.shape
        rows, cols = out.response_mask.nonzero(as_tuple=True)
        targets = out.response_ids[rows, cols]
        if rows.numel() == 0:
            empty = torch.zeros((b, r), dtype=torch.float32, device=self.device)
            if return_hidden:
                return empty, None, rows, cols
            return empty

        full_lens = out.prompt_lens + out.response_lens
        if self.mode == "fast":
            total = int(full_lens.max().item())
            full_ids = torch.full(
                (b, total), self.pad_id, dtype=torch.long, device=self.device
            )
            for i in range(b):
                pl = int(out.prompt_lens[i])
                rl = int(out.response_lens[i])
                full_ids[i, :pl] = out.prompt_ids[i, :pl]
                full_ids[i, pl : pl + rl] = out.response_ids[i, :rl]
            positions = torch.arange(total, device=self.device)[None, :].expand(b, -1)
            hidden = self.model.forward_fast(
                full_ids, positions, seq_lens=full_lens, kv_cache=None
            )
            idx = out.prompt_lens[rows] - 1 + cols
            h = hidden[rows, idx]
        else:
            # ragged full sequences
            lens_list = full_lens.tolist()
            qs = torch.cumsum(full_lens, 0) - full_lens
            pieces = []
            for i, n in enumerate(lens_list):
                pl = int(out.prompt_lens[i])
                rl = int(out.response_lens[i])
                pieces.append(out.prompt_ids[i, :pl])
                pieces.append(out.response_ids[i, :rl])
            ids_packed = torch.cat(pieces)
            row_ids = torch.repeat_interleave(
                torch.arange(b, device=self.device), full_lens
            )
            pos_packed = torch.cat(
                [torch.arange(n, device=self.device) for n in lens_list]
            )
            qc = full_lens.to(torch.int32)
            zeros = torch.zeros(b, dtype=torch.int32, device=self.device)
            cache = self._cache(b)
            hidden = self.model.forward_det(
                ids_packed,
                row_ids,
                pos_packed,
                qs.to(torch.int32),
                qc,
                zeros,
                cache,
                write=True,
                n_tiles=(max(lens_list) + 15) // 16,
            )
            idx = qs[rows] + out.prompt_lens[rows] - 1 + cols
            h = hidden[idx]

        logits = self._lm_logits(h)
        if self.mode == "fast":
            logp_flat = fast.row_log_softmax(logits).gather(-1, targets[:, None]).squeeze(-1)
        else:
            logp_flat = det.selected_logp(logits, targets)
        logp = torch.zeros((b, r), dtype=torch.float32, device=self.device)
        logp[rows, cols] = logp_flat
        if return_hidden:
            return logp, h, rows, cols
        return logp

    # ------------------------------------------------------------------ helpers
    def _lm_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.mode == "fast":
            return fast.lm_logits(hidden, self.model.lm_head_weight)
        return det.lm_logits(hidden, self.model.lm_head_weight)

    def _log_softmax(self, logits: torch.Tensor) -> torch.Tensor:
        if self.mode == "fast":
            return fast.row_log_softmax(logits)
        return det.row_log_softmax(logits)
