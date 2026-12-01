import math
from typing import Dict, List

import torch
from torch import nn


def masked_sparsemax(
    logits: torch.Tensor,
    mask: torch.Tensor,
    dim: int,
) -> torch.Tensor:
    """Euclidean projection onto the simplex with an explicit validity mask."""
    if dim < 0:
        dim += logits.dim()
    expanded_mask = mask
    while expanded_mask.dim() < logits.dim():
        expanded_mask = expanded_mask.unsqueeze(-1)
    expanded_mask = expanded_mask.expand_as(logits)

    masked = logits.masked_fill(~expanded_mask, -1e9)
    shifted = masked - masked.max(dim=dim, keepdim=True).values
    sorted_logits = torch.sort(shifted, dim=dim, descending=True).values
    cumulative = sorted_logits.cumsum(dim=dim)

    shape = [1] * logits.dim()
    shape[dim] = logits.size(dim)
    ranks = torch.arange(
        1,
        logits.size(dim) + 1,
        dtype=logits.dtype,
        device=logits.device,
    ).view(shape)
    support = 1.0 + ranks * sorted_logits > cumulative
    support_size = support.sum(dim=dim, keepdim=True).clamp_min(1)
    tau = (
        cumulative.gather(dim, support_size - 1) - 1.0
    ) / support_size.to(logits.dtype)

    probabilities = torch.clamp(shifted - tau, min=0.0)
    probabilities = probabilities.masked_fill(~expanded_mask, 0.0)
    return probabilities / probabilities.sum(
        dim=dim, keepdim=True
    ).clamp_min(1e-8)


class HierarchicalCodeEncoder(nn.Module):
    """Weighted hierarchical code encoding followed by attention pooling."""

    def __init__(self, vocab_sizes: List[int], embed_dim: int, dropout: float):
        super().__init__()
        self.embeddings = nn.ModuleList(
            [
                nn.Embedding(size, embed_dim, padding_idx=0)
                for size in vocab_sizes
            ]
        )
        self.level_logits = nn.Parameter(torch.zeros(len(vocab_sizes)))
        self.attention = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, 1),
        )
        self.dropout = nn.Dropout(dropout)

    def encode_codes(self, paths: torch.Tensor) -> torch.Tensor:
        depth = paths.size(-1)
        level_embeddings = torch.stack(
            [
                embedding(paths[..., level])
                for level, embedding in enumerate(self.embeddings[:depth])
            ],
            dim=-2,
        )
        level_mask = paths[..., :depth] > 0
        level_weights = torch.softmax(self.level_logits[:depth], dim=0)
        weighted = level_embeddings * level_weights.view(
            *((1,) * (level_embeddings.dim() - 2)), depth, 1
        )
        normalizer = (
            level_mask.to(weighted.dtype)
            * level_weights.view(*((1,) * (level_mask.dim() - 1)), depth)
        ).sum(dim=-1).clamp_min(1e-6)
        return self.dropout(weighted.sum(dim=-2) / normalizer.unsqueeze(-1))

    def pool_codes(
        self,
        code_embeddings: torch.Tensor,
        code_mask: torch.Tensor,
    ) -> torch.Tensor:
        scores = self.attention(code_embeddings).squeeze(-1)
        scores = scores.masked_fill(
            ~code_mask, torch.finfo(scores.dtype).min
        )
        weights = torch.softmax(scores, dim=-1)
        weights = torch.where(
            code_mask.any(dim=-1, keepdim=True),
            weights,
            torch.zeros_like(weights),
        )
        return (weights.unsqueeze(-1) * code_embeddings).sum(dim=-2)


class EviMed(nn.Module):
    """Drug-conditioned Sparsemax evidence selection and additive prediction."""

    def __init__(
        self,
        diag_vocab_sizes: List[int],
        proc_vocab_sizes: List[int],
        num_drugs: int,
        drug_prior_logits: List[float],
        embed_dim: int = 128,
        selector_dim: int = 64,
        dropout: float = 0.1,
        max_visits: int = 20,
        initial_posterior_std: float = 0.02,
        train_samples: int = 4,
        eval_samples: int = 8,
        drug_chunk_size: int = 128,
        variant: str = "deterministic",
    ):
        super().__init__()
        if len(drug_prior_logits) != num_drugs:
            raise ValueError("drug_prior_logits must have one value per drug")
        if initial_posterior_std <= 0:
            raise ValueError("initial_posterior_std must be positive")
        if train_samples < 2 or eval_samples < 1:
            raise ValueError("train_samples must be >=2 and eval_samples >=1")

        if variant not in {"deterministic", "bayesian"}:
            raise ValueError(f"Unknown EviMed variant: {variant}")
        self.variant = variant
        self.num_drugs = int(num_drugs)
        self.embed_dim = int(embed_dim)
        self.selector_dim = int(selector_dim)
        self.max_visits = int(max_visits)
        self.train_samples = int(train_samples)
        self.eval_samples = int(eval_samples)
        self.drug_chunk_size = int(drug_chunk_size)

        self.diag_encoder = HierarchicalCodeEncoder(
            diag_vocab_sizes, embed_dim, dropout
        )
        self.proc_encoder = HierarchicalCodeEncoder(
            proc_vocab_sizes, embed_dim, dropout
        )
        self.history_med_embedding = nn.Embedding(num_drugs, embed_dim)
        self.event_type_embedding = nn.Embedding(3, embed_dim)
        self.relative_visit_embedding = nn.Embedding(max_visits, embed_dim)

        self.visit_fusion = nn.Sequential(
            nn.Linear(embed_dim * 3, embed_dim),
            nn.GELU(),
            nn.LayerNorm(embed_dim),
            nn.Dropout(dropout),
        )
        self.visit_gru = nn.GRU(embed_dim, embed_dim, batch_first=True)
        self.event_norm = nn.LayerNorm(embed_dim)
        self.event_dropout = nn.Dropout(dropout)
        self.selector_key = nn.Sequential(
            nn.Linear(embed_dim * 3, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, selector_dim, bias=False),
        )
        self.grounded_value = nn.Sequential(
            nn.Linear(embed_dim, embed_dim, bias=False),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim, bias=False),
        )
        self.evidence_transform = nn.Sequential(
            nn.Linear(embed_dim, embed_dim, bias=False),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim, bias=False),
        )

        self.selector_query_mean = nn.Parameter(
            torch.empty(num_drugs, selector_dim)
        )
        self.selector_query_log_std = nn.Parameter(
            torch.full(
                (num_drugs, selector_dim),
                math.log(initial_posterior_std),
            )
        ) if variant == "bayesian" else None
        self.deduction_queries = nn.Parameter(
            torch.empty(num_drugs, embed_dim)
        )
        self.null_selector_logits = nn.Parameter(torch.zeros(num_drugs))
        self.score_scale_log = nn.Parameter(torch.zeros(()))
        self.drug_bias = nn.Parameter(
            torch.tensor(drug_prior_logits, dtype=torch.float32)
        )

        nn.init.xavier_uniform_(self.selector_query_mean)
        nn.init.xavier_uniform_(self.deduction_queries)

    def query_kl(self) -> torch.Tensor:
        """KL(q(q_m)||N(0,I)), summed over drugs and query dimensions."""
        if self.selector_query_log_std is None:
            return self.selector_query_mean.new_zeros(())
        variance = self.selector_query_log_std.mul(2.0).exp()
        return 0.5 * (
            variance
            + self.selector_query_mean.square()
            - 1.0
            - 2.0 * self.selector_query_log_std
        ).sum()

    def _relative_positions(self, visit_mask: torch.Tensor) -> torch.Tensor:
        last_visit = visit_mask.long().sum(dim=1).clamp_min(1) - 1
        indices = torch.arange(
            visit_mask.size(1), device=visit_mask.device
        ).view(1, -1)
        return (last_visit.unsqueeze(1) - indices).clamp(
            min=0, max=self.max_visits - 1
        )

    def _visit_context(
        self,
        diag_tokens: torch.Tensor,
        diag_mask: torch.Tensor,
        proc_tokens: torch.Tensor,
        proc_mask: torch.Tensor,
        history_meds: torch.Tensor,
        visit_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, num_visits = visit_mask.shape
        diag_visit = self.diag_encoder.pool_codes(
            diag_tokens.reshape(
                -1, diag_tokens.size(2), self.embed_dim
            ),
            diag_mask.reshape(-1, diag_mask.size(2)),
        ).reshape(batch_size, num_visits, self.embed_dim)
        proc_visit = self.proc_encoder.pool_codes(
            proc_tokens.reshape(
                -1, proc_tokens.size(2), self.embed_dim
            ),
            proc_mask.reshape(-1, proc_mask.size(2)),
        ).reshape(batch_size, num_visits, self.embed_dim)

        med_count = history_meds.sum(dim=-1, keepdim=True)
        med_visit = torch.matmul(
            history_meds, self.history_med_embedding.weight
        ) / med_count.clamp_min(1.0)
        visit_inputs = self.visit_fusion(
            torch.cat([diag_visit, proc_visit, med_visit], dim=-1)
        )
        visit_inputs = visit_inputs * visit_mask.unsqueeze(-1)
        visit_states, _ = self.visit_gru(visit_inputs)
        last = visit_mask.long().sum(dim=1).clamp_min(1) - 1
        rows = torch.arange(batch_size, device=visit_mask.device)
        return visit_states, visit_states[rows, last]

    def _history_events(
        self,
        history_meds: torch.Tensor,
        visit_mask: torch.Tensor,
        relative_positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size = history_meds.size(0)
        med_mask = (history_meds > 0) & visit_mask.unsqueeze(-1)
        counts = med_mask.reshape(batch_size, -1).sum(dim=1)
        max_events = max(int(counts.max().item()), 1)
        tokens = history_meds.new_zeros(
            batch_size, max_events, self.embed_dim
        )
        valid = torch.zeros(
            batch_size,
            max_events,
            dtype=torch.bool,
            device=history_meds.device,
        )
        visit_ids = torch.zeros(
            batch_size,
            max_events,
            dtype=torch.long,
            device=history_meds.device,
        )
        rows, visits, meds = torch.nonzero(med_mask, as_tuple=True)
        if rows.numel():
            starts = counts.cumsum(0) - counts
            positions = torch.arange(
                rows.numel(), device=rows.device
            ) - torch.repeat_interleave(starts, counts)
            tokens[rows, positions] = (
                self.history_med_embedding(meds)
                + self.event_type_embedding.weight[2]
                + self.relative_visit_embedding(
                    relative_positions[rows, visits]
                )
            )
            valid[rows, positions] = True
            visit_ids[rows, positions] = visits
        return tokens, valid, visit_ids

    def _compact(
        self,
        tokens: torch.Tensor,
        mask: torch.Tensor,
        visit_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        counts = mask.sum(dim=1)
        max_events = max(int(counts.max().item()), 1)
        batch_size = tokens.size(0)
        compact_tokens = tokens.new_zeros(
            batch_size, max_events, self.embed_dim
        )
        compact_visit_ids = visit_ids.new_zeros(batch_size, max_events)
        compact_mask = (
            torch.arange(max_events, device=mask.device).unsqueeze(0)
            < counts.unsqueeze(1)
        )
        rows, source = torch.nonzero(mask, as_tuple=True)
        if rows.numel():
            starts = counts.cumsum(0) - counts
            target = torch.arange(
                rows.numel(), device=rows.device
            ) - torch.repeat_interleave(starts, counts)
            compact_tokens[rows, target] = tokens[rows, source]
            compact_visit_ids[rows, target] = visit_ids[rows, source]
        return compact_tokens, compact_mask, compact_visit_ids

    def encode_events(
        self,
        diag_paths: torch.Tensor,
        diag_mask: torch.Tensor,
        proc_paths: torch.Tensor,
        proc_mask: torch.Tensor,
        history_meds: torch.Tensor,
        visit_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        batch_size, num_visits = visit_mask.shape
        relative_positions = self._relative_positions(visit_mask)
        position_embeddings = self.relative_visit_embedding(
            relative_positions
        ).unsqueeze(2)

        diag_tokens = self.diag_encoder.encode_codes(
            diag_paths.reshape(
                batch_size * num_visits, *diag_paths.shape[2:]
            )
        ).reshape(
            batch_size,
            num_visits,
            diag_paths.size(2),
            self.embed_dim,
        )
        proc_tokens = self.proc_encoder.encode_codes(
            proc_paths.reshape(
                batch_size * num_visits, *proc_paths.shape[2:]
            )
        ).reshape(
            batch_size,
            num_visits,
            proc_paths.size(2),
            self.embed_dim,
        )
        diag_valid = diag_mask & visit_mask.unsqueeze(-1)
        proc_valid = proc_mask & visit_mask.unsqueeze(-1)
        visit_states, patient_context = self._visit_context(
            diag_tokens,
            diag_valid,
            proc_tokens,
            proc_valid,
            history_meds,
            visit_mask,
        )

        diag_tokens = (
            diag_tokens
            + self.event_type_embedding.weight[0]
            + position_embeddings
        )
        proc_tokens = (
            proc_tokens
            + self.event_type_embedding.weight[1]
            + position_embeddings
        )
        visit_index = torch.arange(
            num_visits, device=visit_mask.device
        ).view(1, num_visits, 1)
        diag_visit_ids = visit_index.expand(
            batch_size, -1, diag_paths.size(2)
        )
        proc_visit_ids = visit_index.expand(
            batch_size, -1, proc_paths.size(2)
        )
        history_tokens, history_valid, history_visit_ids = (
            self._history_events(
                history_meds, visit_mask, relative_positions
            )
        )

        event_tokens = torch.cat(
            [
                diag_tokens.reshape(batch_size, -1, self.embed_dim),
                proc_tokens.reshape(batch_size, -1, self.embed_dim),
                history_tokens,
            ],
            dim=1,
        )
        event_mask = torch.cat(
            [
                diag_valid.reshape(batch_size, -1),
                proc_valid.reshape(batch_size, -1),
                history_valid,
            ],
            dim=1,
        )
        event_visit_ids = torch.cat(
            [
                diag_visit_ids.reshape(batch_size, -1),
                proc_visit_ids.reshape(batch_size, -1),
                history_visit_ids,
            ],
            dim=1,
        )
        event_tokens, event_mask, event_visit_ids = self._compact(
            event_tokens, event_mask, event_visit_ids
        )
        event_tokens = self.event_dropout(self.event_norm(event_tokens))
        event_tokens = event_tokens * event_mask.unsqueeze(-1)

        gather_index = event_visit_ids.unsqueeze(-1).expand(
            -1, -1, self.embed_dim
        )
        event_visit_context = torch.gather(
            visit_states, dim=1, index=gather_index
        )
        global_context = patient_context.unsqueeze(1).expand(
            -1, event_tokens.size(1), -1
        )
        keys = self.selector_key(
            torch.cat(
                [event_tokens, event_visit_context, global_context],
                dim=-1,
            )
        )
        values = self.grounded_value(event_tokens)
        keys = keys * event_mask.unsqueeze(-1)
        values = values * event_mask.unsqueeze(-1)
        return {
            "keys": keys,
            "values": values,
            "event_mask": event_mask,
            "patient_context": patient_context,
        }

    def forward(
        self,
        diag_paths: torch.Tensor,
        diag_mask: torch.Tensor,
        proc_paths: torch.Tensor,
        proc_mask: torch.Tensor,
        history_meds: torch.Tensor,
        visit_mask: torch.Tensor,
        return_evidence: bool = False,
    ) -> Dict[str, torch.Tensor]:
        encoded = self.encode_events(
            diag_paths,
            diag_mask,
            proc_paths,
            proc_mask,
            history_meds,
            visit_mask,
        )
        keys = encoded["keys"]
        values = encoded["values"]
        event_mask = encoded["event_mask"]
        batch_size, num_events, _ = keys.shape
        sample_count = self.train_samples if self.training else self.eval_samples

        sample_logit_chunks = []
        evidence_chunks = []
        event_score_chunks = []
        null_mask = torch.ones(
            batch_size, 1, dtype=torch.bool, device=keys.device
        )
        selection_mask = torch.cat([event_mask, null_mask], dim=1)
        transformed_values = values + self.evidence_transform(values)

        for start in range(0, self.num_drugs, self.drug_chunk_size):
            end = min(start + self.drug_chunk_size, self.num_drugs)
            query_mean = self.selector_query_mean[start:end]
            sampled_queries = query_mean.unsqueeze(0)
            if self.variant == "bayesian":
                query_std = self.selector_query_log_std[start:end].exp()
                noise = torch.randn(sample_count, end - start, self.selector_dim,
                                    device=keys.device, dtype=keys.dtype)
                sampled_queries = sampled_queries + query_std.unsqueeze(0) * noise
            selector_logits = torch.einsum(
                "bnh,sch->sbnc", keys, sampled_queries
            ) / math.sqrt(self.selector_dim)
            null_logits = self.null_selector_logits[start:end].view(
                1, 1, 1, -1
            ).expand(sampled_queries.size(0), batch_size, 1, -1)
            logits_with_null = torch.cat(
                [selector_logits, null_logits], dim=2
            )
            if self.variant == "deterministic":
                logits_with_null = logits_with_null / 0.1
            sample_mask = selection_mask.unsqueeze(0).expand(sampled_queries.size(0), -1, -1)
            weights = masked_sparsemax(
                logits_with_null, sample_mask, dim=2
            )
            real_weights = weights[:, :, :-1]

            deduction_queries = self.deduction_queries[start:end]
            event_scores = torch.einsum(
                "bnh,ch->bnc", transformed_values, deduction_queries
            ) / math.sqrt(self.embed_dim)
            event_scores = event_scores * self.score_scale_log.exp()
            residual = (
                real_weights * event_scores.unsqueeze(0)
            ).sum(dim=2)
            sample_logit_chunks.append(
                residual
                + self.drug_bias[start:end].view(1, 1, -1)
            )

            if return_evidence and self.variant == "bayesian":
                mean_logits = torch.einsum(
                    "bnh,ch->bnc", keys, query_mean
                ) / math.sqrt(self.selector_dim)
                mean_null = self.null_selector_logits[start:end].view(
                    1, 1, -1
                ).expand(batch_size, 1, -1)
                mean_weights = masked_sparsemax(
                    torch.cat([mean_logits, mean_null], dim=1),
                    selection_mask,
                    dim=1,
                )
                evidence_chunks.append(mean_weights[:, :-1])
            elif return_evidence:
                evidence_chunks.append(real_weights[0])
            if return_evidence:
                event_score_chunks.append(event_scores)

        sample_logits = torch.cat(sample_logit_chunks, dim=2)
        probabilities = torch.sigmoid(sample_logits).mean(dim=0)
        logits = (sample_logits[0] if self.variant == "deterministic"
                  else torch.logit(probabilities.clamp(1e-6, 1.0 - 1e-6)))
        output = {
            "logits": logits,
            "probabilities": probabilities,
            "sample_logits": sample_logits,
            "query_kl": self.query_kl(),
            "event_mask": event_mask,
        }
        if return_evidence:
            output["evidence_weights"] = torch.cat(
                evidence_chunks, dim=2
            )
            output["event_scores"] = torch.cat(
                event_score_chunks, dim=2
            )
        return output
