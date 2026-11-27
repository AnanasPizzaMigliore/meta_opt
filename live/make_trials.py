"""Randomised trial list for the live camera session (run_livecam.sh).

  python3 make_trials.py N_PRODUCTS [FIRST_NUMBER=201] [SEED=2027] > trials.txt
Products come in a random order; each product's four sides (a bent arm, b close, d straight arm, c side without a
date) in a random order within it, so the wearer changes package only between products.
"""
import random
import sys

n = int(sys.argv[1]); first = int(sys.argv[2]) if len(sys.argv) > 2 else 201
rng = random.Random(int(sys.argv[3]) if len(sys.argv) > 3 else 2027)
prods = list(range(first, first + n)); rng.shuffle(prods)
seq = 0
for p in prods:
    sides = list("abdc"); rng.shuffle(sides)
    for c in sides:
        seq += 1
        print(seq, p, c)
