"""Calibration de l'environnement (Jour 5, AVANT tout réglage de l'agent).

Affiche : J_oracle, J_aléatoire, le score exact S de chaque référence pour chaque FPR,
et l'usage de chaque type d'action par la politique oracle (test t12 : « isoler » utile ?).
Cible du plan : les heuristiques doivent obtenir S ≈ 0,3–0,6.
"""
import numpy as np

from env.model import build_model, decode_state, TERMINAL
from env.params import EnvParams, decode_action, action_name, OP_NAMES
from exact import ExactEvaluator
from baselines.heuristics import BASELINES


def main(params=EnvParams()):
    from dataclasses import replace
    for fpr in (0.05, 0.15, 0.30):
        m = build_model(replace(params, fpr=fpr))
        ev = ExactEvaluator(m)
        print(f"\n=== FPR = {fpr:.2f} ===  J_oracle = {ev.J_oracle:.3f}   J_alé = {ev.J_random:.3f}")
        for name, mk in BASELINES.items():
            r = ev.evaluate_obs_policy(mk())
            print(f"  {name:28s} J = {r['J']:8.3f}   S = {r['S']:.3f}")

    # Usage des actions par l'oracle (indépendant du FPR)
    pol = ev.policy_oracle
    counts = {"attendre": 0, **{op: 0 for op in OP_NAMES}}
    for i in range(TERMINAL):
        op, _ = decode_action(pol[i])
        counts["attendre" if op is None else OP_NAMES[op]] += 1
    print("\nOracle : nombre d'états (sur 768) par type d'action :", counts)
    iso = [i for i in range(TERMINAL) if decode_action(pol[i])[0] == 0]
    for i in iso[:5]:
        print("   ex. isoler :", "".join("VPCX"[s] for s in decode_state(i)), "->", action_name(pol[i]))
    print(f"Oracle depuis l'état initial : {action_name(pol[0])}")


if __name__ == "__main__":
    main()
