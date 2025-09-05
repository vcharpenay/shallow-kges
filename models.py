from pykeen.models import ERModel
from pykeen.nn import Embedding
from pykeen.nn.modules import Interaction
from pykeen.nn.representation import Representation
from pykeen.regularizers import LpRegularizer, NoRegularizer
from pykeen.triples import KGInfo
from torch import Tensor, cat, abs, where
from torch.nn.init import xavier_uniform_, xavier_normal_, uniform_, normal_, zeros_, constant_
from torch.linalg import vector_norm, vecdot
from typing import Union, Mapping, Sequence, Any

from math import sqrt

def map_coordinatewise(h, t):
    h, l_h, _ = h
    t, _, l_t = t

    return (h, l_h), (t, l_t)

def map_cross_coordinate(h, t):
    h, l_h, _ = h
    t, _, l_t = t

    t1, t2 = t.tensor_split(2, dim=-1)
    t = cat((t2, t1), dim=-1)

    return (h, l_h), (t, l_t)

def map_z(h, t):
    h, l_h, _ = h
    t, _, l_t = t

    h1, h2 = h.tensor_split(2, dim=-1)
    h = cat((h1, h1, h2), dim=-1)

    t1, t2 = t.tensor_split(2, dim=-1)
    t = cat((t1, t2, t2), dim=-1)

    return (h, l_h), (t, l_t)

def map_both(h, t):
    h, l_h, _ = h
    t, _, l_t = t

    h1, h2 = h.tensor_split(2, dim=-1)
    h = cat((h1, h2, h1, h2), dim=-1)

    t1, t2 = t.tensor_split(2, dim=-1)
    t = cat((t1, t2, t2, t1), dim=-1)

    return (h, l_h), (t, l_t)

def map_expressive(h, t):
    h, l_h, _ = h
    t, _, l_t = t

    # ensure that unsqueezed dimensions are tiled
    t_h, t_t = zip(*[
        (
            s_t if s_h == 1 and s_t > 1 else 1,
            s_h if s_t == 1 and s_h > 1 else 1,
        )
        for s_h, s_t in zip(h.size(), t.size())
    ])

    h = h.tile(t_h)
    t = t.tile(t_t)

    h2 = cat((h, t), dim=-1)
    t2 = cat((t, h), dim=-1)

    return (h2, l_h), (t2, l_t)

def apply_mod(e, mod):
    return e.sign() * (e.abs() % mod)

def apply_emb_margin(l_h, l_r, l_t, *, mask=""):
    if "h" not in mask: l_h = 0
    if "r" not in mask: l_r = 0
    if "t" not in mask: l_t = 0

    l = l_h + l_r + l_t
    l.squeeze_(-1)

    return l

def apply_norm_margin(hr, t):
    hr_norm = vector_norm(hr, dim=-1)
    t_norm = vector_norm(t, dim=-1)

    return hr_norm**2 + t_norm**2

def pwise_dist(dist, d):
    w = 2 * d + 1
    k = d * (w - 1/w)

    return where(
        dist < d,
        dist / w,
        dist * w - k
    )

class LinearInteraction(Interaction):
    """
    Interaction defined as the distance between (e*w_r + b_r) and f,
    with some margin
    """

    p: int
    wb: str
    mu: str
    mod: float
    margin: Union[str, int]

    entity_shape = ("d", "f", "f")
    relation_shape = ("e", "e", "e", "f")

    def __init__(
        self,
        *args,
        p=1,
        wb="wb", # or "w" or "b"
        mu="cwise", # or "cc", "both"
        mod=float("inf"), # coordinates are modulo [-mod,mod]
        margin="r", # or "ht", "hrt", "norm" or an int for a fixed margin,
        aggr="norm", # or "dot" or "pow" or "pwise"
        **kwargs
    ) -> None:
        super().__init__(*args, **kwargs)
    
        self.p = p
        self.wb = wb
        self.mu = mu
        self.mod = mod
        self.margin = margin
        self.aggr = aggr

    def forward(self, h, r, t):
        if self.mu == "cwise": map = map_coordinatewise
        elif self.mu == "cc": map = map_cross_coordinate
        elif self.mu == "z": map = map_z
        elif self.mu == "both": map = map_both
        elif self.mu == "expressive": map = map_expressive
        # TODO else raise Error

        (h, l_h), (t, l_t) = map(h, t)

        h = apply_mod(h, self.mod)
        t = apply_mod(t, self.mod)

        w_r, b_r, d_r, l_r = r

        if "w" not in self.wb: w_r = 1
        if "b" not in self.wb: b_r = 0

        # TODO is that consistent with RotatE?
        hr = apply_mod(h * w_r, self.mod)
        hr = apply_mod(hr + b_r, self.mod)

        if isinstance(self.margin, int): l = self.margin
        elif self.margin == "norm": l = apply_norm_margin(hr, t)
        elif self.margin in ("r", "ht", "hrt") :
            l = apply_emb_margin(l_h, l_r, l_t, mask=self.margin)
        # TODO else raise Error

        if self.aggr == "norm":
            return l - vector_norm(hr - t, ord=self.p, dim=-1)
        elif self.aggr == "pow":
            return l - (hr - t).abs().pow(self.p).sum(dim=-1)
        elif self.aggr == "pwise":
            dist = pwise_dist((hr - t).abs(), d_r)
            return l - vector_norm(dist, ord=self.p, dim=-1)
        elif self.aggr == "dot":
            return vecdot(hr, t)
        # TODO else raise Error

class LinearModel(ERModel):

    def __init__(
            self,
            *,
            triples_factory: KGInfo,
            embedding_dim = 50,
            initializer=normal_,
            initializer_kwargs=dict(std=1.0e-03,),
            p = 2,
            wb="wb",
            mu="cwise",
            mod=float("inf"),
            margin="r",
            aggr="norm",
            norm="vec",
            init_margin=1,
            with_reg=False,
            skip_checks: bool = False,
            **kwargs
    ) -> None:
        reg = LpRegularizer if with_reg else NoRegularizer
        reg_args = \
            dict(weight=0.01, p=2.0, normalize=True) if with_reg \
            else dict()
        
        # initializer=xavier_normal_
        # initializer=uniform_
        # initializer_kwargs=dict(a=-sqrt_d, b=sqrt_d)

        e_args = dict(
            embedding_dim=embedding_dim,
            initializer=initializer,
            initializer_kwargs=initializer_kwargs,
            regularizer=reg,
            regularizer_kwargs=reg_args
        )

        if mu == "both": dim_factor = 2
        elif mu == "expressive": dim_factor = 2
        elif mu == "z": dim_factor = 1.5
        else: dim_factor = 1

        w_args = dict(
            embedding_dim=int(embedding_dim * dim_factor),
            initializer=uniform_,
            initializer_kwargs=dict(a=-1,b=1),
            regularizer=reg,
            regularizer_kwargs=reg_args
        )

        b_args = dict(
            embedding_dim=int(embedding_dim * dim_factor),
            # initializer=xavier_normal_,
            # initializer=uniform_,
            # initializer_kwargs=dict(a=-sqrt_d, b=sqrt_d),
            initializer=normal_,
            initializer_kwargs=dict(std=1.0e-03,),
            regularizer=reg,
            regularizer_kwargs=reg_args
        )

        d_args = dict(
            embedding_dim=int(embedding_dim * dim_factor),
            # initializer=xavier_normal_,
            initializer=uniform_
        )

        margin_args = dict(
            embedding_dim=1,
            # initializer=zeros_
            initializer=constant_,
            initializer_kwargs=dict(val=init_margin)
        )

        super().__init__(
            triples_factory=triples_factory,
            interaction=LinearInteraction,
            interaction_kwargs=dict(p=p, wb=wb, mu=mu, mod=mod, margin=margin, aggr=aggr), 
            entity_representations=Embedding, 
            entity_representations_kwargs=[e_args, margin_args, margin_args],
            relation_representations=Embedding, 
            relation_representations_kwargs=[w_args, b_args, d_args, margin_args],
            skip_checks=skip_checks,
            **kwargs
        )

class ComplExAltInteraction(Interaction):

    p = 2

    entity_shape = ("d", "d")
    relation_shape = ("e", "e")

    def __init__(self, *args, p=2, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        self.p = p

    def forward(self, h, r, t):
        h_r, h_i = h
        t_r, t_i = t
        r_r, r_i = r

        hr1 = h_r * r_r
        hr2 = h_i * r_r
        hr3 = h_r * r_i
        hr4 = h_i * -r_i

        t1 = t_r
        t2 = t_i
        t3 = t_i
        t4 = t_r

        # hr = cat((hr1, hr2, hr3, hr4), dim=-1)
        # t = cat((t1, t2, t3, t4), dim=-1)

        # return -vector_norm(hr - t, ord=self.p, dim=-1)

        return -(vector_norm(hr1 - t1, ord=self.p, dim=-1) \
            + vector_norm(hr2 - t2, ord=self.p, dim=-1) \
            + vector_norm(hr3 - t3, ord=self.p, dim=-1) \
            - vector_norm(-hr4 - t4, ord=self.p, dim=-1))

        # return vecdot(hr1, t1) \
        #     + vecdot(hr2, t2) \
        #     + vecdot(hr3, t3) \
        #     + vecdot(hr4, t4)

class ComplExAlt(ERModel):

    def __init__(
            self,
            *,
            triples_factory: KGInfo,
            embedding_dim = 50,
            p: int | None = None,
            skip_checks: bool = False,
            **kwargs
    ) -> None:
        args = dict(
            embedding_dim=embedding_dim // 2,
            regularizer=LpRegularizer,
            regularizer_kwargs=dict(
                weight=0.01,
                p=2.0,
                normalize=True
            )
        )

        super().__init__(
            triples_factory=triples_factory,
            interaction=ComplExAltInteraction,
            interaction_kwargs=dict(p=p), 
            entity_representations=Embedding, 
            entity_representations_kwargs=[args, args],
            relation_representations=Embedding, 
            relation_representations_kwargs=[args, args],
            skip_checks=skip_checks,
            **kwargs
        )

class CrossProductInteraction(Interaction):

    p = 2

    entity_shape = ("d",)
    relation_shape = ("d", "d", "d", "d", "e")

    def __init__(self, *args, p=2, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        if p: self.p = p

    def forward(self, h, r, t):
        rh, rt, rw, rb, l = r

        ht = h*rw + rb - t

        h = h - rh
        t = t - rt

        l = abs(l).squeeze(-1)

        return l - (
            vector_norm(ht, ord=self.p, dim=-1) +
            vector_norm(h, ord=self.p, dim=-1) +
            vector_norm(t, ord=self.p, dim=-1)
        )

class CrossProductModel(ERModel):

    def __init__(
            self,
            *,
            triples_factory: KGInfo,
            embedding_dim = 50,
            p: int | None = None,
            skip_checks: bool = False,
            **kwargs
    ) -> None:
        # for optimal gradient flow through sigmoid
        sqrt_d = 1 / sqrt(embedding_dim)

        args = dict(
            embedding_dim=embedding_dim,
            initializer=uniform_,
            initializer_kwargs=dict(a=-sqrt_d, b=sqrt_d),
        )

        scale_args = dict(
            embedding_dim=embedding_dim,
            initializer=uniform_,
            initializer_kwargs=dict(a=-1, b=1),
        )

        margin_args = dict(
            embedding_dim=1,
        )

        super().__init__(
            triples_factory=triples_factory,
            interaction=CrossProductInteraction,
            interaction_kwargs=dict(p=p), 
            entity_representations=Embedding, 
            entity_representations_kwargs=args,
            relation_representations=Embedding, 
            relation_representations_kwargs=[args, args, scale_args, args, margin_args],
            skip_checks=skip_checks,
            **kwargs
        )