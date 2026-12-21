MASK_64 = (1 << 64) - 1

def _truncate(x):
    return x & MASK_64

def _rotate_left(x, n):
    x &= MASK_64
    return _truncate((x << n) | (x >> (64 - n)))

def splitmix64(state):
    state = _truncate(state + 0x9E3779B97F4A7C15)
    z = state
    z = _truncate((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9)
    z = _truncate((z ^ (z >> 27)) * 0x94D049BB133111EB)
    return z ^ (z >> 31), state

class Generator(object):

    def __init__(self, seed):
        if not (0 <= seed <= MASK_64):
            raise ValueError("seed outside 64 bits: %r" % seed)
        state = seed
        self.state = []
        for _ in range(4):
            value, state = splitmix64(state)
            self.state.append(value)

    def integer(self):
        s = self.state
        result = _truncate(_rotate_left(_truncate(s[1] * 5), 7) * 9)
        t = _truncate(s[1] << 17)
        s[2] ^= s[0]
        s[3] ^= s[1]
        s[1] ^= s[2]
        s[0] ^= s[3]
        s[2] ^= t
        s[3] = _rotate_left(s[3], 45)
        return result

    def float(self):
        return (self.integer() >> 11) * (2.0 ** -53)

    def floats(self, how_many):
        return [self.float() for _ in range(how_many)]

    def integers(self, how_many):
        return [self.integer() for _ in range(how_many)]
