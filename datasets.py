from random import random, randint
from pykeen.datasets.base import PathDataset
from numpy import ndarray
from os.path import exists
from os import mkdir

def gen_closed_path(gen_train, gen_eval):
    train = []
    eval = []

    for i in range(0, 200*3, 3):
        train += gen_train(i, i+1, i+2)
        eval += gen_eval(i, i+1, i+2)

    test = sample(eval, 50)

    eval = filter(eval, test)
    valid = sample(eval, 50)

    eval = filter(eval, valid)
    train = train + eval
    
    return train, valid, test

def sample(data, nb_chunks):
    """
    Sample n items from data split in n chunks (one item per chunk)
    """
    if nb_chunks == 0 or len(data) < nb_chunks: return set()

    chunk_size = len(data) // nb_chunks

    indices = [
        randint(i * chunk_size, (i+1) * chunk_size - 1)
        for i in range(nb_chunks)
    ]

    data = list(data)

    return { data[i] for i in indices }

def filter(data1, data2):
    return [ t for t in set(data1) - set(data2) ]

def save(filename, data):
    with open(filename, "w") as f:
        for s, p, o in data:
            f.write(f"{s}\t{p}\t{o}\n")

class IdGenerator:

    cur_id = 0
    
    def gen(self):
        id = self.cur_id
        self.cur_id += 1
        return id

class GeneratedDataset(PathDataset):

    name: str

    def __init__(
            self,
            eager = False,
            create_inverse_triples = False,
            load_triples_kwargs = None
    ):
        super().__init__(
            f"data/{self.name}/train.tsv",
            f"data/{self.name}/test.tsv",
            f"data/{self.name}/valid.tsv",
            eager,
            create_inverse_triples,
            load_triples_kwargs
        )

    @classmethod
    def _generate(cls, **kwargs):
        None

    @classmethod
    def generate(cls, **kwargs):
        train, valid, test = cls._generate(**kwargs)

        if not exists("data"): mkdir("data")
        if not exists(f"data/{cls.name}"): mkdir(f"data/{cls.name}")

        save(f"data/{cls.name}/train.tsv", train)
        save(f"data/{cls.name}/valid.tsv", valid)
        save(f"data/{cls.name}/test.tsv", test)

class ClosedPathRule(GeneratedDataset):

    name = "cpr"

    @classmethod
    def _infer_once(cls, triples):
        body = {
            (s1, o2)
            for s1, p1, o1 in triples if 0 == p1
            for s2, p2, o2 in triples if o1 == s2 and 1 == p2
        }

        return set(), set(), { (s, 2, o) for s, o in body }

    @classmethod
    def _generate(
        cls,
        nb_triples=1000,
        nb_entities=750,
        nb_rels_ext=2, # by extension
        max_inf=5
    ):
        train = {
            (
                randint(0, nb_entities - 1),
                randint(0, nb_rels_ext - 1),
                randint(0, nb_entities - 1)
            )
            for _ in range(nb_triples)
        }

        eval = set()
        both = set()

        for _ in range(max_inf):
            train_inf, eval_inf, both_inf = cls._infer_once(train | eval | both)

            # FIXME len(ds - inf)
            if len(train_inf | eval_inf | both_inf) == 0: break

            train |= train_inf
            eval |= eval_inf
            both |= both_inf

        eval = eval | sample(both, len(both) // 3 * 2)

        test = sample(eval, len(eval) // 2)
        valid = eval - test

        train = train | both - eval

        return train, valid, test

class ClosedPathRuleR(ClosedPathRule):
    """
    r(X, Y), s(Y, Z) -> t(X, Z)
    r(X, Y) -> r(Y, X)
    """

    name = "cpr-r"

    @classmethod
    def _infer_once(cls, triples):
        r_head = {
            (o, 0, s)
            for s, p, o in triples if 0 == p
        }

        rst_head = {
            (s1, 2, o2)
            for s1, p1, o1 in triples if 0 == p1
            for s2, p2, o2 in triples if o1 == s2 and 1 == p2
        }

        return r_head, set(), rst_head

class ClosedPathRuleRST(ClosedPathRule):
    """
    r(X, Y), s(Y, Z) -> t(X, Z)
    s(X, Y), r(Y, Z) -> t(X, Z)
    r(X, Y) -> r(Y, X)
    s(X, Y) -> s(Y, X)
    """

    name = "cpr-rst"

    @classmethod
    def _infer_once(cls, triples):
        r_head = {
            (o, 0, s)
            for s, p, o in triples if 0 == p
        }

        s_head = {
            (o, 1, s)
            for s, p, o in triples if 1 == p
        }

        rst_head = {
            (s1, 2, o2)
            for s1, p1, o1 in triples if 0 == p1
            for s2, p2, o2 in triples if o1 == s2 and 1 == p2
        }

        rst_head |= {
            (s1, 2, o2)
            for s1, p1, o1 in triples if 1 == p1
            for s2, p2, o2 in triples if o1 == s2 and 0 == p2
        }

        return r_head | s_head, set(), rst_head

class ClosedPathRuleT(ClosedPathRule):
    """
    r(X, Y), s(Y, Z) -> t(X, Z)
    s(X, Y), r(Y, Z) -> t(X, Z)
    """

    name = "cpr-t"

    @classmethod
    def _infer_once(cls, triples):
        rst_head = {
            (s1, 2, o2)
            for s1, p1, o1 in triples if 0 == p1
            for s2, p2, o2 in triples if o1 == s2 and 1 == p2
        }

        rst_head |= {
            (s1, 2, o2)
            for s1, p1, o1 in triples if 1 == p1
            for s2, p2, o2 in triples if o1 == s2 and 0 == p2
        }

        return set(), set(), rst_head

class ClosedPathRuleRT(ClosedPathRule):
    """
    r(X, Y), s(Y, Z) -> t(X, Z)
    s(X, Y), r(Y, Z) -> t(X, Z)
    r(X, Y) -> r(Y, X)
    """

    name = "cpr-rt"

    @classmethod
    def _infer_once(cls, triples):
        r_head = {
            (o, 0, s)
            for s, p, o in triples if 0 == p
        }

        rst_head = {
            (s1, 2, o2)
            for s1, p1, o1 in triples if 0 == p1
            for s2, p2, o2 in triples if o1 == s2 and 1 == p2
        }

        rst_head |= {
            (s1, 2, o2)
            for s1, p1, o1 in triples if 1 == p1
            for s2, p2, o2 in triples if o1 == s2 and 0 == p2
        }

        return r_head, set(), rst_head

class ClosedPathRuleRS(ClosedPathRule):
    """
    r(X, Y), s(Y, Z) -> t(X, Z)
    r(X, Y) -> r(Y, X)
    s(X, Y) -> s(Y, X)
    """

    name = "cpr-rs"

    @classmethod
    def _infer_once(cls, triples):
        r_head = {
            (o, 0, s)
            for s, p, o in triples if 0 == p
        }

        s_head = {
            (o, 1, s)
            for s, p, o in triples if 1 == p
        }

        rst_head = {
            (s1, 2, o2)
            for s1, p1, o1 in triples if 0 == p1
            for s2, p2, o2 in triples if o1 == s2 and 1 == p2
        }

        return r_head | s_head, set(), rst_head

class ClosedPathRuleRTU(ClosedPathRule):
    """
    r(X, Y), s(Y, Z), t(Z, A) -> u(A, X)
    t(X, Y), s(Y, Z), r(Z, A) -> u(A, X)
    r(X, Y) -> r(Y, X)
    t(X, Y) -> t(Y, X)
    """

    name = "cpr-rtu"

    @classmethod
    def _infer_once(cls, triples):
        r_head = {
            (o, 0, s)
            for s, p, o in triples if 0 == p
        }

        t_head = {
            (o, 2, s)
            for s, p, o in triples if 1 == p
        }

        rstu_head = {
            (s1, 3, o3)
            for s1, p1, o1 in triples if 0 == p1
            for s2, p2, o2 in triples if o1 == s2 and 1 == p2
            for s3, p3, o3 in triples if o2 == s3 and 2 == p3
        }

        rstu_head |= {
            (s1, 3, o3)
            for s1, p1, o1 in triples if 2 == p1
            for s2, p2, o2 in triples if o1 == s2 and 1 == p2
            for s3, p3, o3 in triples if o2 == s3 and 0 == p3
        }

        return r_head | t_head, set(), rstu_head
    
    @classmethod
    def _generate(cls, **kwargs):
        # kwargs["nb_entities"] = 200
        kwargs["nb_rels_ext"] = 3

        return super()._generate(**kwargs)

class IntersectionRule(GeneratedDataset):

    name = "ir"

    @classmethod
    def _generate(cls):
        train = []
        eval = []

        for i in range(0, 200*2, 2):
            train += [
                (i, 0, i+1), (i, 1, i+1),
            ]

            eval += [(i, 2, i+1)]

        test = sample(eval, 50)

        eval = filter(eval, test)
        valid = sample(eval, 50)

        eval = filter(eval, valid)
        train = train + eval

        return train, valid, test

def generate_all():
    ClosedPathRule.generate()
    ClosedPathRuleR.generate()
    ClosedPathRuleT.generate()
    ClosedPathRuleRS.generate()
    ClosedPathRuleRST.generate()
    ClosedPathRuleRT.generate()
    ClosedPathRuleRTU.generate()