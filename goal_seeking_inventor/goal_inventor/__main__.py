import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

from .engine import SearchConfig, solve_case
from .io import dump_json, generate_dataset, load_cases, select_cases, write_results
from .source import extract_document, audit_source


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compositional invention candidates in explicitly synthetic engineering models")
    sub = parser.add_subparsers(dest="command",required=True)
    extract = sub.add_parser("extract",help="Read DOCX provenance and the sample tables")
    extract.add_argument("document",type=Path)
    extract.add_argument("--out",type=Path,default=Path("source_cases.json"))
    extract.add_argument("--audit-out",type=Path,help="Optional source range/sample audit JSON")
    export = sub.add_parser("catalog",help="Export editable case controls, goals, and primitive effects")
    export.add_argument("--out",type=Path,default=Path("cases.json"))
    for name in ("run","datasets"):
        command = sub.add_parser(name)
        command.add_argument("--cases",default="all",help="all, document, 1-10, or 1,4,9")
        command.add_argument("--config",type=Path,help="Editable catalog JSON; model functions stay in models.py")
        command.add_argument("--out",type=Path,default=Path("results" if name=="run" else "datasets"))
        command.add_argument("--seed",type=int,default=42)
        if name=="datasets":
            command.add_argument("--rows",type=int,default=1000)
    run = sub.choices["run"]
    run.add_argument("--goal",type=float,help="Override goal when exactly one case is selected")
    run.add_argument("--tolerance",type=float,help="Override tolerance for exactly one case")
    run.add_argument("--trials",type=int,default=70)
    run.add_argument("--refinement-rounds",type=int,default=6)
    run.add_argument("--max-mechanisms",type=int,default=3)
    run.add_argument("--stress-scenarios",type=int,default=24)
    run.add_argument("--context-uncertainty",type=float,default=0.04)
    run.add_argument("--actuator-uncertainty",type=float,default=0.005)
    run.add_argument("--output-uncertainty",type=float,default=0.002)
    run.add_argument("--effect-min",type=float,default=0.65)
    run.add_argument("--source-manifest",type=Path,default=None)
    run.add_argument("--prior-catalog",type=Path,help='JSON mapping case ids to known structures, e.g. {"1":[[],["m1"],["m1","m2"]]}')
    whitening = sub.add_parser("whiten",help="Optional aligned whitening of supplied numeric embeddings")
    whitening.add_argument("--embeddings",type=Path,required=True)
    whitening.add_argument("--concepts",type=Path,required=True)
    whitening.add_argument("--out",type=Path,default=Path("whitening"))
    args = parser.parse_args(argv)
    try:
        if args.command=="extract":
            manifest = extract_document(args.document)
            dump_json(args.out,manifest)
            if args.audit_out:
                dump_json(args.audit_out,audit_source(manifest))
            print(f"Extracted {manifest['document_case_count']} cases; missing ids: {manifest['missing_case_ids']}")
        elif args.command=="catalog":
            dump_json(args.out,[c.to_dict() for c in load_cases()])
            print(f"Wrote {args.out}")
        elif args.command=="whiten":
            import numpy as np
            from .cw import AlignedWhitening
            x,y = np.load(args.embeddings,allow_pickle=False),np.load(args.concepts,allow_pickle=False)
            if len(x)!=len(y):
                raise ValueError("Embeddings and concept labels must have identical row counts")
            cutoff = int(0.8*len(x))
            if len(x)-cutoff<3:
                raise ValueError("Need at least three held-out rows")
            model = AlignedWhitening().fit(x[:cutoff],y[:cutoff])
            z = model.transform(x)
            args.out.mkdir(parents=True,exist_ok=True)
            model.save(args.out/"transform.npz")
            np.save(args.out/"aligned_embeddings.npy",z)
            correlations = [float(np.corrcoef(z[cutoff:,i],y[cutoff:,i])[0,1]) for i in range(model.n_concepts)]
            dump_json(args.out/"metrics.json",{"training_rows":cutoff,"heldout_rows":len(x)-cutoff,
                      "heldout_concept_correlations":[v if np.isfinite(v) else None for v in correlations],
                      "scope":"ZCA plus orthogonal concept alignment; no neural encoder is trained"})
            print(f"Wrote aligned embeddings and held-out diagnostics to {args.out}")
        else:
            cases = select_cases(load_cases(args.config),args.cases)
            if args.command=="datasets":
                for case in cases:
                    generate_dataset(case,args.out/f"case_{case.id:02d}.csv",args.rows,args.seed)
                dump_json(args.out/"metadata.json",{"rows_per_case":args.rows,"seed":args.seed,
                    "case_count":len(cases),"scope":"New synthetic correlated time series, not document observations; no empirical support", 
                    "temporal_model":"output[t]=0.8*output[t-1]+0.2*static_response[t]", 
                    "fault_model":"risk proxy multiplied by 1.8 during middle 10 percent", 
                    "optimizer_model":"static or fixed horizon response without this lag", 
                    "cases":[c.to_dict() for c in cases]})
                print(f"Wrote {len(cases)} synthetic datasets to {args.out}")
            else:
                if args.goal is not None or args.tolerance is not None:
                    if len(cases)!=1:
                        raise ValueError("Goal overrides require exactly one selected case")
                    overrides = {k:v for k,v in {"goal":args.goal,"tolerance":args.tolerance}.items() if v is not None}
                    cases = [replace(cases[0],**overrides)]
                    from .io import validate_case
                    validate_case(cases[0])
                config = SearchConfig(seed=args.seed,random_trials=args.trials,refinement_rounds=args.refinement_rounds,
                    max_mechanisms=args.max_mechanisms,heldout_scenarios=args.stress_scenarios,
                    context_uncertainty=args.context_uncertainty,actuator_uncertainty=args.actuator_uncertainty,
                    output_uncertainty=args.output_uncertainty,effect_min=args.effect_min)
                config.validate()
                manifest = json.loads(args.source_manifest.read_text(encoding="utf-8")) if args.source_manifest else None
                priors = json.loads(args.prior_catalog.read_text(encoding="utf-8")) if args.prior_catalog else {}
                results = []
                for case in cases:
                    result = solve_case(case,config,priors.get(str(case.id)))
                    results.append(result)
                    print(f"Case {case.id:02d}: {result['best']['status']}; {result['feasible_invention_count']} qualifying combinations",flush=True)
                write_results(results,args.out,manifest)
                print(f"Wrote results.json, summary.csv, and report.md to {args.out}")
    except (ValueError,OSError,KeyError,TypeError,ImportError) as exc:
        parser.exit(2,f"Error: {exc}\n")
    return 0


if __name__=="__main__":
    sys.exit(main())
