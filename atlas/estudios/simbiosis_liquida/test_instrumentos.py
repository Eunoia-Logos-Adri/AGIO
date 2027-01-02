import tempfile
import os
import random
from pathlib import Path
from instrumentos import nuevas_unicas, vistazo_archivo

rng = random.Random(20270102)
for _ in range(500):
    base = [rng.randrange(15) for _ in range(rng.randrange(50))]
    candidates = [rng.randrange(20) for _ in range(rng.randrange(50))]
    reference = base.copy()
    expected = []
    for x in candidates:
        if x not in reference:
            expected.append(x)
            reference.append(x)
    assert nuevas_unicas(iter(base), iter(candidates)) == expected
assert nuevas_unicas([" a "], ["a", " b ", "b"], str.strip) == [" b "]
assert nuevas_unicas(["x", "x"], ["x"]) == []
with tempfile.TemporaryDirectory() as d:
    p = Path(d) / "data"
    for _ in range(500):
        data = rng.randbytes(rng.randrange(1000))
        a, b = rng.randrange(1000), rng.randrange(1000)
        p.write_bytes(data)
        x = vistazo_archivo(p, a, b)
        na = min(len(data), a)
        nb = min(len(data) - na, b)
        assert x == {"inicio": data[:na], "final": data[len(data)-nb:],
                     "total_bytes": len(data), "omitidos_bytes": len(data)-na-nb}
    with p.open("wb") as f:
        f.write(b"START")
        f.seek((1 << 30) - 3)
        f.write(b"END")
    x = vistazo_archivo(p)
    assert x["inicio"].startswith(b"START")
    assert x["final"].endswith(b"END")
    assert len(x["inicio"]) + len(x["final"]) == 8192
    assert x["omitidos_bytes"] == 1073733632
    if hasattr(os, "mkfifo"):
        fifo = Path(d) / "fifo"
        os.mkfifo(fifo)
        try:
            vistazo_archivo(fifo)
        except ValueError:
            pass
        else:
            raise AssertionError("FIFO accepted")
    for bad in (-1, 0.1, True):
        try:
            vistazo_archivo(p, bad)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid budget accepted")

# Count comparisons for the illustrative linear scan.
class Item:
    eq = 0
    def __init__(self, value):
        self.value = value
    def __eq__(self, other):
        Item.eq += 1
        return self.value == other.value
    def __hash__(self):
        return hash(self.value)

base = [Item(i) for i in range(10000)]
repeated = [Item(9999) for _ in range(1000)]
Item.eq = 0
assert all(x in base for x in repeated)
linear = Item.eq
Item.eq = 0
assert nuevas_unicas(base, repeated) == []
hashed = Item.eq
assert linear == 10000000 and hashed == 1000
print("500+500 synthetic cases; sparse 1 GiB: 8192 excerpt bytes")
print(f"Equality comparisons: linear={linear}, set={hashed}")
