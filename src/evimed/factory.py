from .data import build_prior_logits
from .model import EviMed


def build_model(config: dict, processed: dict) -> EviMed:
    model = config["model"]
    metadata = processed["metadata"]
    return EviMed(
        diag_vocab_sizes=list(metadata["diag_vocab_sizes"]),
        proc_vocab_sizes=list(metadata["proc_vocab_sizes"]),
        num_drugs=int(metadata["num_drugs"]),
        drug_prior_logits=build_prior_logits(processed),
        embed_dim=int(model["embed_dim"]),
        selector_dim=int(model["selector_dim"]),
        dropout=float(model["dropout"]),
        max_visits=int(model["max_visits"]),
        initial_posterior_std=float(model["initial_posterior_std"]),
        train_samples=int(model["train_samples"]),
        eval_samples=int(model["eval_samples"]),
        drug_chunk_size=int(model["drug_chunk_size"]),
        variant=model.get("variant", "deterministic"),
    )
