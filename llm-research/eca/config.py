from dataclasses import dataclass
import math

@dataclass
class ExpConfig:
    # ---- data ----
    W: int = 24
    H: int = 20
    C: int = 6
    seed: int = 0
    n_train_classes: int = 70
    # Which rule classes are train vs held-out. Deliberately separate from
    # `seed`: `seed` also drives model init and eval initial-condition draws,
    # so folding the split into it makes every seed a different experiment
    # (198/58 vs 206/50 vs 207/49 rules, different chaotic-rule composition).
    # Defaults to unchanged behaviour: seed 0 -> 198/58.
    split_seed: int = 0

    # ---- model ----
    arm: str = "full"                 # "baseline" | "ablation" | "full"
    d_model: int = 128
    n_layers: int = 2                 # expander blocks
    n_heads: int = 4
    n_steps: int = 8                  # engine recurrent depth (the parameter lock)
    engine_expand: int = 2
    quantizer: str = "fsq"            # "fsq" | "binary" | "none"
    fsq_levels: tuple = (4,) * 8
    n_code_dims: int = 8              # used when quantizer == "binary"

    # ---- training ----
    steps: int = 4000
    batch_size: int = 32
    lr: float = 3e-4
    eval_batches: int = 20
    device: str = "cpu"

    # ---- pilot / bias controls ----
    # When True, training batches are drawn from ALL 256 rules (train + held),
    # removing any possibility of generalisation, while scoring is completely
    # unchanged (`seen` still evaluates on train_rules, `held` still on
    # held_rules). This isolates pure pool-difficulty asymmetry from the
    # measured gap. See the pilot experiment.
    control: bool = False

    # Positive control (§ pilot). When > 0, training AND the `seen` scoring
    # pool use only the rules from the first `train_class_subset` training
    # classes (deterministic order, see `eca.data.rule_subset`); `held` is
    # unchanged. A model trained on far fewer rules should generalise worse
    # to the held pool -- a clearly positive gap is the known-correct
    # answer, which is what the positive control checks the instrument can
    # still detect. 0 disables subsetting (uses all n_train_classes).
    train_class_subset: int = 0

    # ---- code-health tracking ----
    # When > 0 and the model has a quantiser, record code usage/entropy at
    # every multiple of this many training steps. 0 disables tracking.
    code_health_every: int = 0

    # Collapse-diagnosis hypothesis 2: nothing in the loss rewards code
    # usage. When > 0, this coefficient scales a differentiable batch-level
    # code-entropy bonus (see eca.quantizers.*.soft_batch_entropy_bits),
    # SUBTRACTED from the training loss so higher code entropy lowers loss.
    # 0 disables it -- exactly current (pre-diagnosis) behaviour.
    code_entropy_bonus: float = 0.0

    # Collapse-diagnosis hypothesis 4: mean-pooling the context window is
    # permutation-invariant in the cell embeddings, so ContextEncoder's
    # pre-quantisation output is (measured) >99% explained by an affine
    # function of context bit-density alone -- a ~4.6-bit summary, not the
    # ~8 bits needed to identify a rule. "attention" replaces the mean pool
    # with a single learned query attending over the context block, which
    # can weight positions by content instead of averaging them away.
    # "mean" (default) is exactly the pre-diagnosis behaviour.
    encoder_pool: str = "mean"        # "mean" | "attention"

    @property
    def T(self) -> int:
        return self.W * self.H

    @property
    def context_tokens(self) -> int:
        return self.W * self.C

    @property
    def rollout_tokens(self) -> int:
        return self.W * (self.H - self.C)

    @property
    def code_bits(self) -> float:
        """Uniform (conservative) charge for transmitting the code, in bits."""
        if self.quantizer == "fsq":
            return float(sum(math.log2(l) for l in self.fsq_levels))
        if self.quantizer == "binary":
            return float(self.n_code_dims)
        return 0.0
