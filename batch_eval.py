from pykeen.pipeline import pipeline, PipelineResult
from pykeen.datasets import Nations, FB15k237, WN18RR, Countries, Kinships, UMLS
from pykeen.models import TransE, RotatE, BoxE, MuRE, ComplEx, SimplE
from pykeen.evaluation import RankBasedEvaluator
from pykeen.losses import AdversarialBCEWithLogitsLoss, NSSALoss, BCEWithLogitsLoss
from pykeen.training import SLCWATrainingLoop
from pykeen.regularizers import LpRegularizer, NoRegularizer
from torch.optim import Adam

from json import dump

from datasets import ClosedPathRule, ClosedPathRuleT, ClosedPathRuleR, ClosedPathRuleRS, ClosedPathRuleRST, ClosedPathRuleRT, ClosedPathRuleRTU
from models import LinearModel, ComplExAlt, CrossProductModel

MODELS = {
    "TransE": TransE,
    "RotatE": RotatE,
    "BoxE": BoxE,
    "MuRE": MuRE,
    "SimplE": SimplE,
    "ComplEx": ComplEx,
    "ComplExAlt": ComplExAlt,
    "CrossProductModel": CrossProductModel,
    "LinearModel": LinearModel
}

LOSSES = {
    "AdversarialBCEWithLogitsLoss": AdversarialBCEWithLogitsLoss,
    "NSSALoss": NSSALoss,
    "BCEWithLogitsLoss": BCEWithLogitsLoss
}

REGULARIZERS = {
    "NoRegularizer": NoRegularizer,
    "LpRegularizer": LpRegularizer
}

# datasets = [Countries, Kinships, UMLS]
datasets = [ClosedPathRule, ClosedPathRuleT, ClosedPathRuleR, ClosedPathRuleRS, ClosedPathRuleRST, ClosedPathRuleRT, ClosedPathRuleRTU]
# datasets = [FB15k237]
# datasets = [WN18RR]

d = 40
margin = 3

# d = 200
# margin = 9

# d = 100
# margin = 6

configs = (
    { "m": "TransE", "margs": dict(embedding_dim=d, scoring_fct_norm=2), "l": "NSSALoss", "largs": dict(margin=margin) },
    { "m": "RotatE", "margs": dict(embedding_dim=d//2), "l": "NSSALoss", "largs": dict(margin=margin) },
    { "m": "BoxE", "margs": dict(embedding_dim=d//2, p=2), "l": "NSSALoss", "largs": dict(margin=margin) },
    { "m": "MuRE", "margs": dict(embedding_dim=d, p=2), "l": "AdversarialBCEWithLogitsLoss" },
    { "m": "ComplEx", "margs": dict(embedding_dim=d//2), "l": "AdversarialBCEWithLogitsLoss" },
    { "m": "SimplE", "margs": dict(embedding_dim=d//2), "l": "AdversarialBCEWithLogitsLoss" },
    {
        "m": "LinearModel",
        "margs": {
            "embedding_dim": d,
            "wb": "w", "mu": "cwise", "margin": "r"
        },
        "l": "AdversarialBCEWithLogitsLoss",
    },
    {
        "m": "LinearModel",
        "margs": {
            "embedding_dim": d,
            "wb": "b", "mu": "cwise", "margin": "r"
        },
        "l": "AdversarialBCEWithLogitsLoss",
    },
    {
        "m": "LinearModel",
        "margs": {
            "embedding_dim": d,
            "wb": "wb", "mu": "cwise", "margin": "r",
            "init_margin": 3
        },
        "l": "AdversarialBCEWithLogitsLoss",
    },
    {
        "m": "LinearModel",
        "margs": {
            "embedding_dim": d,
            "wb": "w", "mu": "cc", "margin": "r"
        },
        "l": "AdversarialBCEWithLogitsLoss",
    },
    {
        "m": "LinearModel",
        "margs": {
            "embedding_dim": d,
            "wb": "b", "mu": "cc", "margin": "r"
        },
        "l": "AdversarialBCEWithLogitsLoss",
    },
    {
        "m": "LinearModel",
        "margs": {
            "embedding_dim": d,
            "wb": "wb", "mu": "cc", "margin": "r",
            "init_margin": 3
        },
        "l": "AdversarialBCEWithLogitsLoss",
    },
    # {
    #     "m": "LinearModel",
    #     "margs": {
    #         "embedding_dim": d,
    #         "wb": "wb", "mu": "z", "margin": "r"
    #     },
    #     "l": "AdversarialBCEWithLogitsLoss",
    # },
    {
        "m": "LinearModel",
        "margs": {
            "embedding_dim": d,
            "wb": "w", "mu": "both", "margin": "r"
        },
        "l": "AdversarialBCEWithLogitsLoss",
    },
    {
        "m": "LinearModel",
        "margs": {
            "embedding_dim": d,
            "wb": "wb", "mu": "both", "margin": "r",
            "init_margin": 3
        },
        "l": "AdversarialBCEWithLogitsLoss",
    },
    {
        "m": "LinearModel",
        "margs": {
            "embedding_dim": d,
            "wb": "wb", "mu": "cwise", "aggr": "dot",
        },
        "l": "AdversarialBCEWithLogitsLoss",
    },
    {
        "m": "LinearModel",
        "margs": {
            "embedding_dim": d,
            "wb": "wb", "mu": "cwise", "margin": "norm",
        },
        "l": "AdversarialBCEWithLogitsLoss",
    },
    {
        "m": "LinearModel",
        "margs": {
            "embedding_dim": d,
            "wb": "wb", "mu": "cwise", "margin": 3, "aggr": "pow"
        },
        "l": "AdversarialBCEWithLogitsLoss",
    },
    {
        "m": "LinearModel",
        "margs": {
            "embedding_dim": d,
            "wb": "wb", "mu": "cwise", "margin": 3
        },
        "l": "AdversarialBCEWithLogitsLoss",
    },
    {
        "m": "LinearModel",
        "margs": {
            "embedding_dim": d,
            "wb": "wb", "mu": "cwise", "margin": "ht"
        },
        "l": "AdversarialBCEWithLogitsLoss",
    },
    {
        "m": "LinearModel",
        "margs": {
            "embedding_dim": d,
            "wb": "wb", "mu": "cwise", "margin": "norm", "aggr": "pow"
        },
        "l": "AdversarialBCEWithLogitsLoss",
    },
    {
        "m": "LinearModel",
        "margs": {
            "embedding_dim": d,
            "wb": "wb", "mu": "cwise", "margin": "r", "aggr": "pwise",
            "init_margin": 3
        },
        "l": "AdversarialBCEWithLogitsLoss"
    },
    {
        "m": "LinearModel",
        "margs": {
            "embedding_dim": d,
            "wb": "b", "mu": "cwise", "margin": "r", "aggr": "pwise"
        },
        "l": "AdversarialBCEWithLogitsLoss",
    },
    {
        "m": "LinearModel",
        "margs": {
            "embedding_dim": d,
            "wb": "b", "mu": "cc", "margin": "r", "aggr": "pwise"
        },
        "l": "AdversarialBCEWithLogitsLoss",
    },
    {
        "m": "LinearModel",
        "margs": {
            "embedding_dim": d,
            "wb": "wb", "mu": "cc", "margin": "r", "aggr": "pwise"
        },
        "l": "AdversarialBCEWithLogitsLoss",
    },
    {
        "m": "LinearModel",
        "margs": {
            "embedding_dim": d,
            "wb": "wb", "mu": "both", "margin": "r", "aggr": "pwise"
        },
        "l": "AdversarialBCEWithLogitsLoss",
    },
    {
        "m": "LinearModel",
        "margs": {
            "embedding_dim": d,
            "wb": "wb", "mu": "cwise", "margin": "r",
            "init_margin": 3
        },
        "l": "AdversarialBCEWithLogitsLoss",
        "dsargs": { "create_inverse_triples": True }
    },
)

def collect_values(obj: dict):
    vals = obj.values()

    leaves = [ str(v) for v in vals if not isinstance(v, dict) ]
    children = [ collect_values(c) for c in vals if isinstance(c, dict) ]

    return '_'.join(leaves + children) 

def train(
    ds,
    config,
    negs=10,
    epochs=500,
    batch_size=256,
    lr=1e-2,
    patience=3
):
    return pipeline(
        model=MODELS[config["m"]],
        model_kwargs=config["margs"],
        loss=LOSSES[config["l"]],
        loss_kwargs=config["largs"],

        dataset=ds,
        dataset_kwargs=config["dsargs"],

        training_loop=SLCWATrainingLoop,
        negative_sampler_kwargs=dict(num_negs_per_pos=negs),
        training_kwargs=dict(
            num_epochs=epochs,
            batch_size=batch_size,
        ),
        stopper="early",
        stopper_kwargs=dict(patience=patience,relative_delta=0.005,frequency=10),

        optimizer=Adam,
        optimizer_kwargs=dict(lr=lr),

        evaluator_kwargs=dict(batch_size=32)
    )

def log(config_name, ds, run, result):
    result_path = f"results/{ds}/{config_name}/{run}"

    result.save_to_directory(result_path, save_replicates=False)

    with open(f"{result_path}/config.json", "w") as f:
        dump(config, f)

    with open(f"{result_path}/entities.tsv", "w") as f:
        for emb in result.model.entity_representations:
            t = emb()
            if t.dim() < 2: t = t.unsqueeze(-1)

            for i in range(t.size(0)):
                for j in range(t.size(1)):
                    f.write(f"{i}\t{j}\t{t[i,j]}\n")
            
            f.write("\n\n")

    with open(f"{result_path}/relations.tsv", "w") as f:
        for emb in result.model.relation_representations:
            t = emb()
            if t.dim() < 2: t = t.unsqueeze(-1)

            for i in range(t.size(0)):
                for j in range(t.size(1)):
                    f.write(f"{i}\t{j}\t{t[i,j]}\n")
            
            f.write("\n\n")

for ds in datasets:
    ds_name = ds.__name__

    with open(f"{ds_name}.tsv", "w") as perf_file:
        for run in range(5):
            for config in configs:
                if "margs" not in config: config["margs"] = dict()
                if "largs" not in config: config["largs"] = dict()
                if "dsargs" not in config: config["dsargs"] = dict()

                config_name = collect_values(config)

                # FIXME KeyError if ds is an unknown class
                if ds in [ClosedPathRule, ClosedPathRuleT, ClosedPathRuleR, ClosedPathRuleRS, ClosedPathRuleRST, ClosedPathRuleRT, ClosedPathRuleRTU]: ds = ds()

                # result:PipelineResult = train(ds, config)
                result:PipelineResult = train(ds, config, negs=10, epochs=500, batch_size=256, lr=1e-1, patience=1)
                # result:PipelineResult = train(ds, config, negs=50, epochs=500, batch_size=256, lr=1e-3, patience=1)

                h1 = result.get_metric("both.optimistic.hits_at_1")
                h3 = result.get_metric("both.optimistic.hits_at_3")
                h10 = result.get_metric("both.optimistic.hits_at_10")
                mrr = result.get_metric("both.optimistic.inverse_harmonic_mean_rank")

                perf_file.write(f"{config_name}\t{run}\t{h1}\t{h3}\t{h10}\t{mrr}\n")

                log(config_name, ds_name, run, result)
