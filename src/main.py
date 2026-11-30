"""Pipeline principal. Uso:
uv run python src/main.py [--only base|ensemble|final|interp|robustez|vazamento] [--skip-gate]

Sem --only: gate -> divisão -> base -> ensemble -> final -> interp -> robustez -> vazamento.
"""
import argparse

import config
import data
import evaluate
import final_eval
import gate
import interpret
import models_base
import models_ensemble
import robustez
import split as split_mod
import vazamento

STAGES = ["base", "ensemble", "final", "interp", "robustez", "vazamento"]
MODELS = ["dummy", "logistic", "cart", "mlp", "random_forest", "gbm"]
NEEDS_TRAINING = {"final", "interp", "robustez", "vazamento"}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=STAGES, help="rodar só uma etapa")
    ap.add_argument("--skip-gate", action="store_true", help="pular o gate de sanidade (lento)")
    return ap


def check_prerequisites(stage: str) -> None:
    """`final` e `interp` consomem saídas de `base` e `ensemble`; falha cedo se faltarem."""
    needed = [config.PREDS_DIR / f"{m}_{s}.csv" for m in MODELS for s in ("val", "test")]
    needed += [config.RESULTS_DIR / f"best_params_{k}.json" for k in ("base", "ensemble")]
    missing = [p for p in needed if not p.exists()]
    if missing:
        names = ", ".join(p.name for p in missing)
        raise SystemExit(
            f"Etapa '{stage}' precisa de resultados de 'base' e 'ensemble' (faltam: {names}). "
            "Rode antes: uv run python src/main.py --only base && "
            "uv run python src/main.py --only ensemble (ou rode sem --only)."
        )


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    stages = [args.only] if args.only else STAGES

    # falhar antes de qualquer trabalho caro se faltarem pré-requisitos
    for s in stages:
        if s in NEEDS_TRAINING and not ({"base", "ensemble"} <= set(stages)):
            check_prerequisites(s)

    data.download_raw()
    X, y = data.load_clean()
    print(data.sanity_report(X, y), "\n")
    if not args.skip_gate:
        gate.run_gate(X, y)

    split = split_mod.load_split(X, y)
    print(f"Divisão: train={len(split['X_train'])} val={len(split['X_val'])} "
          f"test={len(split['X_test'])}")

    if "base" in stages:
        models_base.run(split)
    if "ensemble" in stages:
        models_ensemble.run(split)

    if {"base", "ensemble"} & set(stages):
        print("\nMétricas na validação (PR-AUC é a métrica principal):")
        print(evaluate.summary_table(split, "val").round(4).to_string())

    if "final" in stages:
        print("\n=== Etapa 2: avaliação final (teste, calibração, limiar de Bayes) ===")
        final_eval.main()
    if "interp" in stages:
        print("\n=== Etapa 2: interpretabilidade e custo computacional ===")
        interpret.main()
    if "robustez" in stages:
        print("\n=== Etapa 3: robustez a outras divisões (5 sementes) ===")
        robustez.main()
    if "vazamento" in stages:
        print("\n=== Etapa 3: demonstração do vazamento (duration) ===")
        vazamento.main()


if __name__ == "__main__":
    main()
