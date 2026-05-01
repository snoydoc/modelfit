"""
cli.py
Modelfit -- entry point.
Five commands: novice | expert | single | report | contribute

Usage:
    python cli.py novice
    python cli.py expert
    python cli.py single --model qwen3:4b
    python cli.py single --model qwen3:4b --preset coding
    python cli.py report --last
    python cli.py contribute

Pure stdlib -- zero external dependencies.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import datetime

# ---------------------------------------------------------------------------
#  Lazy imports -- only loaded when the relevant command runs.
#  This keeps startup time near-zero.
# ---------------------------------------------------------------------------

def _import_detect():
    from detect.hardware import detect as hw_detect, summary as hw_summary
    from detect.ollama_check import check as ollama_check, summary as ck_summary, fix_instructions
    from detect.models_catalog import fetch as catalog_fetch, summary as cat_summary
    return hw_detect, hw_summary, ollama_check, ck_summary, fix_instructions, catalog_fetch, cat_summary

def _import_benchmark():
    from benchmark.runner import RunnerConfig, run as bench_run, quick_rank
    from benchmark.prompts import get_preset, ALL_PROMPTS
    return RunnerConfig, bench_run, quick_rank, get_preset, ALL_PROMPTS

def _import_recommender():
    from recommender.profiles import score as rec_score, TARGET_THRESHOLDS
    from recommender.installer import install_recommended, is_installed_locally, pull
    return rec_score, install_recommended, TARGET_THRESHOLDS, is_installed_locally, pull

def _import_reporter():
    from reporter import save_session, load_last_session, render_summary
    return save_session, load_last_session, render_summary


# ---------------------------------------------------------------------------
#  Constants
# ---------------------------------------------------------------------------

MODELFIT_DIR  = os.path.join(os.path.expanduser("~"), ".modelfit")
RESULTS_LOCAL = os.path.join(os.path.dirname(__file__), "results", "local")
VERSION       = "1.0.0"

BANNER = f"""
  __  __           _      _  __ _ _
 |  \\/  | ___   __| | ___| |/ _(_) |_
 | |\\/| |/ _ \\ / _` |/ _ \\ | |_| | __|
 | |  | | (_) | (_| |  __/ |  _| | |_
 |_|  |_|\\___/ \\__,_|\\___|_|_| |_|\\__|  v{VERSION}

 Stop guessing. Start measuring.
"""


# ---------------------------------------------------------------------------
#  Shared helpers
# ---------------------------------------------------------------------------

def _print_banner():
    print(BANNER)


def _sep(char: str = "=", width: int = 60):
    print(char * width)


def _header(title: str):
    _sep()
    print(f"  {title}")
    _sep()


def _check_ollama_or_exit(fix_instructions_fn, ck):
    """Print issues and exit if Ollama is not installed."""
    if not ck.installed:
        print("\n  [ERROR] Ollama is not installed or not in PATH.")
        print("  Install it from: https://ollama.com/download")
        sys.exit(1)
    if not ck.api_reachable:
        print("\n  [ERROR] Ollama is installed but the API is not reachable.")
        print("  Run: ollama serve")
        sys.exit(1)
    fixes = fix_instructions_fn(ck)
    if fixes:
        print("\n  [WARNING] Environment issues detected:")
        for f in fixes:
            print(f"  {f}")
        print()


def _ensure_dirs():
    os.makedirs(MODELFIT_DIR,  exist_ok=True)
    os.makedirs(RESULTS_LOCAL, exist_ok=True)


def _save_result(session_dict: dict, profile_dict: dict | None, rec_dict: dict | None):
    """Save a benchmark session to results/local/."""
    _ensure_dirs()
    ts   = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(RESULTS_LOCAL, f"session_{ts}.json")
    data = {
        "modelfit_version": VERSION,
        "saved_at": ts,
        "hardware": profile_dict,
        "session": session_dict,
        "recommendations": rec_dict,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"\n  [SAVED] {path}")
    return path


def _load_last_result() -> dict | None:
    """Load the most recent session JSON from results/local/."""
    if not os.path.isdir(RESULTS_LOCAL):
        return None
    files = sorted(
        [f for f in os.listdir(RESULTS_LOCAL) if f.endswith(".json")],
        reverse=True,
    )
    if not files:
        return None
    path = os.path.join(RESULTS_LOCAL, files[0])
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
#  Command : novice
# ---------------------------------------------------------------------------

def cmd_novice(args):
    """
    NOVICE mode:
      1. Detect hardware
      2. Check Ollama
      3. Fetch compatible models from ollama.com
      4. Quick pre-test (3 prompts x 1 run on up to 5 candidates)
      5. Score + recommend
      6. Ask to install recommended models
    """
    _print_banner()
    _header("NOVICE MODE -- Automatic setup")

    hw_detect, hw_summary, ollama_check, ck_summary, fix_instructions, catalog_fetch, cat_summary = _import_detect()
    RunnerConfig, bench_run, quick_rank, get_preset, ALL_PROMPTS = _import_benchmark()
    rec_score, install_recommended, _thresholds, _installed_fn, _pull_fn = _import_recommender()

    # Step 1 -- hardware
    print("\n  Detecting hardware...")
    profile = hw_detect()
    print(f"  {hw_summary(profile)}")

    # Step 2 -- Ollama
    print("\n  Checking Ollama...")
    ck = ollama_check()
    print(f"  {ck_summary(ck)}")
    _check_ollama_or_exit(fix_instructions, ck)

    # Step 3 -- catalog
    print("\n  Searching for compatible models on ollama.com...")
    catalog = catalog_fetch(profile=profile, mode="novice", verbose=True)
    print(f"  {cat_summary(catalog)}")

    if not catalog.models:
        print("\n  No compatible models found. Check your internet connection.")
        sys.exit(1)

    # Show candidates
    gpu_models = [m for m in catalog.models if m.fits_gpu][:5]
    candidates = gpu_models if gpu_models else catalog.models[:5]

    print(f"\n  Top {len(candidates)} candidates for your hardware ({profile.tier}):")
    for m in candidates:
        fit = "GPU" if m.fits_gpu else "CPU"
        print(f"    [{fit}] {m.name:<40} ~{m.estimated_vram_mb:>5} MB VRAM")

    # Step 4 -- quick pre-test
    print("\n  Running quick pre-test (3 prompts x 1 run per model)...")
    print("  This takes ~2-5 minutes depending on your hardware.")
    print()

    prompts  = get_preset("quick")
    config   = RunnerConfig(
        models    = [m.name for m in candidates],
        prompts   = prompts,
        num_runs  = 1,
        save_dir  = RESULTS_LOCAL,
    )
    session = bench_run(config)

    # Step 5 -- score
    result = rec_score(session, profile=profile)
    print()
    _header("RESULTS")
    print(result.summary())

    # Step 6 -- install
    print()
    recs_dict = result.to_dict()["recommendations"]
    install_recommended(recs_dict)

    _save_result(session.to_dict(), profile.to_dict(), recs_dict)
    print("\n  Done! Run 'python cli.py report --last' to see full results.")


# ---------------------------------------------------------------------------
#  Command : expert
# ---------------------------------------------------------------------------

def cmd_expert(args):
    """
    EXPERT mode:
      1. Detect hardware
      2. Show full model catalogue with filters
      3. User selects models (include / exclude)
      4. Configure benchmark (runs, prompts, timeout)
      5. Full benchmark
      6. Score + report
    """
    _print_banner()
    _header("EXPERT MODE -- Full control")

    hw_detect, hw_summary, ollama_check, ck_summary, fix_instructions, catalog_fetch, cat_summary = _import_detect()
    RunnerConfig, bench_run, quick_rank, get_preset, ALL_PROMPTS = _import_benchmark()
    rec_score, install_recommended, _thresholds, _installed_fn, _pull_fn = _import_recommender()

    # Hardware + Ollama check
    print("\n  Detecting hardware...")
    profile = hw_detect()
    print(f"  {hw_summary(profile)}")

    ck = ollama_check()
    print(f"  {ck_summary(ck)}")
    _check_ollama_or_exit(fix_instructions, ck)

    # Catalog
    print("\n  Fetching model catalog...")
    catalog = catalog_fetch(profile=profile, mode="expert", verbose=True)
    print(f"  {cat_summary(catalog)}")

    if not catalog.models:
        print("\n  No models found. Falling back to locally installed models.")
        import subprocess
        raw = subprocess.run(["ollama", "list"], capture_output=True, text=True)
        local_names = [
            line.split()[0] for line in raw.stdout.splitlines()[1:]
            if line.strip()
        ]
        print(f"  Found {len(local_names)} local models: {', '.join(local_names)}")
        selected_models = local_names
    else:
        # Display full catalogue grouped by GPU / CPU fit
        gpu_models = [m for m in catalog.models if m.fits_gpu]
        cpu_models = [m for m in catalog.models if not m.fits_gpu]

        print("\n  -- GPU-compatible models --")
        for i, m in enumerate(gpu_models, 1):
            print(f"    [{i:>2}] {m.name:<45} ~{m.estimated_vram_mb:>5} MB VRAM  {m.description[:40]}")

        offset = len(gpu_models)
        print("\n  -- CPU-only models (large, overnight recommended) --")
        for i, m in enumerate(cpu_models, offset + 1):
            print(f"    [{i:>2}] {m.name:<45} ~{m.estimated_ram_mb // 1024:>3} GB RAM")

        all_models = gpu_models + cpu_models
        print()
        raw_sel = input(
            "  Select models (numbers separated by commas, or 'all' for all GPU-fit, or 'q' to quit): "
        ).strip()

        if raw_sel.lower() == "q":
            print("  Aborted.")
            return

        if raw_sel.lower() == "all":
            selected_models = [m.name for m in gpu_models]
        else:
            selected_models = []
            for part in raw_sel.split(","):
                try:
                    idx = int(part.strip()) - 1
                    if 0 <= idx < len(all_models):
                        selected_models.append(all_models[idx].name)
                except ValueError:
                    pass

        if not selected_models:
            print("  No valid models selected. Aborted.")
            return

    print(f"\n  Selected : {', '.join(selected_models)}")

    # Configure benchmark
    print("\n  Benchmark configuration:")
    print("  Preset options: quick (3 prompts) | coding (6) | full (18) | or a category name")
    preset_input = input("  Preset [quick]: ").strip() or "quick"
    prompts = get_preset(preset_input)
    if not prompts:
        print(f"  Unknown preset '{preset_input}', using 'quick'.")
        prompts = get_preset("quick")

    runs_input = input("  Runs per prompt [3]: ").strip() or "3"
    try:
        num_runs = max(1, min(10, int(runs_input)))
    except ValueError:
        num_runs = 3

    print(f"\n  Starting: {len(selected_models)} models x {len(prompts)} prompts x {num_runs} runs")
    print(f"  Estimated time: {len(selected_models) * len(prompts) * num_runs} inference calls\n")

    config = RunnerConfig(
        models   = selected_models,
        prompts  = prompts,
        num_runs = num_runs,
        save_dir = RESULTS_LOCAL,
    )
    session = bench_run(config)

    result = rec_score(session, profile=profile)
    print()
    _header("RESULTS")
    print(result.summary())

    recs_dict = result.to_dict()["recommendations"]
    _save_result(session.to_dict(), profile.to_dict(), recs_dict)
    print("\n  Done! Run 'python cli.py report --last' to see full results.")


# ---------------------------------------------------------------------------
#  Command : single
# ---------------------------------------------------------------------------

def cmd_single(args):
    """
    SINGLE mode: benchmark one specific model.
    python cli.py single --model qwen3:4b [--preset quick] [--runs 3]
    """
    _print_banner()
    _header(f"SINGLE MODE -- {args.model}")

    hw_detect, hw_summary, ollama_check, ck_summary, fix_instructions, *_ = _import_detect()
    RunnerConfig, bench_run, quick_rank, get_preset, _ = _import_benchmark()
    rec_score, _install_fn, _thresholds, _installed_fn, _pull_fn = _import_recommender()

    profile = hw_detect()
    print(f"  {hw_summary(profile)}")

    ck = ollama_check()
    print(f"  {ck_summary(ck)}")
    _check_ollama_or_exit(fix_instructions, ck)

    preset  = args.preset if hasattr(args, "preset") and args.preset else "quick"
    prompts = get_preset(preset)
    if not prompts:
        print(f"  Unknown preset '{preset}'. Using 'quick'.")
        prompts = get_preset("quick")

    num_runs = args.runs if hasattr(args, "runs") and args.runs else 3

    print(f"\n  Model   : {args.model}")
    print(f"  Preset  : {preset} ({len(prompts)} prompts)")
    print(f"  Runs    : {num_runs}")
    print()

    config = RunnerConfig(
        models   = [args.model],
        prompts  = prompts,
        num_runs = num_runs,
        save_dir = RESULTS_LOCAL,
    )
    session = bench_run(config)

    ranking = quick_rank(session)
    if ranking:
        r = ranking[0]
        print()
        _header("RESULT")
        print(f"  Model     : {r['model']}")
        print(f"  Tier      : {r['tier']}")
        print(f"  Speed     : {r['tok_s_avg']} tok/s")
        print(f"  TTFT      : {r['ttft_ms']:.0f} ms")
        print(f"  VRAM used : {r['vram_mb']:.0f} MB")
        print(f"  Errors    : {r['errors']}")
    else:
        print("\n  No results (model may have crashed).")

    _save_result(session.to_dict(), profile.to_dict(), None)


# ---------------------------------------------------------------------------
#  Command : run  (adaptive model selection)
# ---------------------------------------------------------------------------

def cmd_run(args):
    """
    RUN mode: adaptive model selection.

    Phases:
      1. Detect hardware + Ollama
      2. Fetch catalogue (mode="run", VRAM ascending)
      3. Loop: for each candidate
           a. pull (with confirmation unless --auto-pull)
           b. quick bench (PRESET_QUICK, 1 run)
           c. score -> if meets_target(args.target) -> STOP
      4. Optional full bench on winner (--full-bench)
      5. Save + report
    """
    _print_banner()
    _header("RUN MODE -- Adaptive model selection")

    hw_detect, hw_summary, ollama_check, ck_summary, fix_instructions, catalog_fetch, cat_summary = _import_detect()
    RunnerConfig, bench_run, quick_rank, get_preset, ALL_PROMPTS = _import_benchmark()
    rec_score, install_recommended, TARGET_THRESHOLDS, is_installed_locally, pull_fn = _import_recommender()

    target = getattr(args, "target", "balanced")
    auto_pull = getattr(args, "auto_pull", False)
    dry_run = getattr(args, "dry_run", False)
    full_bench = getattr(args, "full_bench", False)

    # -- Phase 1 : Environnement --
    print("\n  Detecting hardware...")
    profile = hw_detect()
    print(f"  {hw_summary(profile)}")

    ck = ollama_check()
    print(f"  {ck_summary(ck)}")
    _check_ollama_or_exit(fix_instructions, ck)

    # -- Phase 2 : Catalogue --
    print("\n  Fetching compatible models (sorted lightest -> heaviest)...")
    catalog = catalog_fetch(profile=profile, mode="run", verbose=True)
    print(f"  {cat_summary(catalog)}")

    if not catalog.models:
        print("\n  No compatible models found for your hardware.")
        print("  Try: python cli.py expert -- to browse all models manually.")
        sys.exit(1)

    candidates = catalog.models
    thresholds = TARGET_THRESHOLDS.get(target, TARGET_THRESHOLDS["balanced"])

    print(f"\n  Target   : {target} "
          f"(>= {thresholds['min_tok_s']} tok/s, score >= {thresholds['min_score']:.2f})")
    print(f"  Candidates ({len(candidates)}):")
    for i, m in enumerate(candidates, 1):
        tier_tag = "GPU" if m.fits_gpu else "CPU"
        print(f"    [{i:>2}] [{tier_tag}] {m.name:<42} ~{m.estimated_vram_mb:>5} MB")

    if dry_run:
        print("\n  [DRY RUN] Plan shown above. No inference will run.")
        return

    # -- Phase 3 : Boucle adaptative --
    winner = None
    all_results: list = []

    for m in candidates:
        _sep("-")
        print(f"\n  Testing : {m.name}")

        # 3a. Pull si necessaire
        if not is_installed_locally(m.name):
            if auto_pull:
                print(f"  Auto-pulling {m.name}...")
                ok, err = pull_fn(m.name, ask_confirmation=False)
                if not ok:
                    print(f"  [SKIP] Pull failed: {err}")
                    continue
            else:
                try:
                    answer = input(
                        f"  {m.name} is not installed. Pull it? [Y/n] "
                    ).strip().lower()
                except (EOFError, KeyboardInterrupt):
                    print("\n  Skipped.")
                    continue
                if answer in ("n", "no"):
                    print("  Skipped.")
                    continue
                ok, err = pull_fn(m.name, ask_confirmation=False)
                if not ok:
                    print(f"  [SKIP] Pull failed: {err}")
                    continue
        else:
            print(f"  Already installed.")

        # 3b. Quick bench (1 run, PRESET_QUICK)
        print(f"  Running quick benchmark (3 prompts x 1 run)...")
        config = RunnerConfig(
            models=[m.name],
            prompts=get_preset("quick"),
            num_runs=1,
            save_dir=RESULTS_LOCAL,
        )
        session = bench_run(config)

        # 3c. Score + decision
        result = rec_score(session, profile=profile)
        best = result.best_model()

        if best is None or best.tok_s_avg <= 0:
            print(f"  -> No valid result (crash or OOM). Skipping.")
            continue

        print(
            f"  -> {best.tok_s_avg:.1f} tok/s "
            f"| score {best.score_final:.2f} "
            f"| [{best.speed_label}]"
        )
        all_results.append(result)

        if result.meets_target(target):
            print(f"\n  [OK] Target '{target}' met ! Stopping search.")
            winner = best
            break
        else:
            print(
                f"  [--] Below target "
                f"({thresholds['min_tok_s']} tok/s "
                f"/ score {thresholds['min_score']:.2f}). Trying next..."
            )

    # Si aucun modele ne passe le seuil
    if winner is None:
        if all_results:
            print(f"\n  [WARNING] No model met the '{target}' target.")
            print(f"  Recommending best available anyway:")
            best_result = max(
                all_results,
                key=lambda r: r.best_model().score_final if r.best_model() else 0,
            )
            winner = best_result.best_model()
            if winner:
                print(f"  -> {winner.model} ({winner.tok_s_avg:.1f} tok/s)")
                print(f"  Tip: try 'modelfit run --target quality' for a lower threshold.")
        else:
            print("\n  No models could be tested (all skipped or crashed).")
            return

    if winner is None:
        return

    # -- Phase 4 : Full bench optionnel --
    if full_bench:
        print(f"\n  Running full benchmark on {winner.model}...")
        print(f"  (PRESET_CODING, 3 runs -- takes ~15-30 min)")
        config_full = RunnerConfig(
            models=[winner.model],
            prompts=get_preset("coding"),
            num_runs=3,
            save_dir=RESULTS_LOCAL,
        )
        session_full = bench_run(config_full)
        result_full = rec_score(session_full, profile=profile)
        print()
        _header("FULL BENCH RESULTS")
        print(result_full.summary())
        _save_result(
            session_full.to_dict(),
            profile.to_dict(),
            {k: v.to_dict() for k, v in result_full.recommendations.items()},
        )

    # -- Phase 5 : Rapport final --
    _sep()
    _header("RECOMMENDATION")
    print(f"  Model   : {winner.model}")
    print(f"  Speed   : {winner.tok_s_avg:.1f} tok/s [{winner.speed_label}]")
    print(f"  Score   : {winner.score_final:.2f} / 1.00")
    print(f"  VRAM    : {winner.vram_avg_mb:.0f} MB")
    print(f"\n  Run 'python cli.py report --last' for full details.")


# ---------------------------------------------------------------------------
#  Command : report
# ---------------------------------------------------------------------------

def cmd_report(args):
    """
    REPORT mode: display results from the last (or specified) session.
    python cli.py report --last
    """
    _print_banner()
    _header("REPORT")

    data = _load_last_result()
    if not data:
        print("  No saved sessions found in results/local/")
        print("  Run 'python cli.py novice' or 'python cli.py single' first.")
        return

    print(f"  Session : {data.get('saved_at', '?')}")
    hw = data.get("hardware", {})
    if hw:
        gpu = (hw.get("primary_gpu") or {})
        print(f"  Hardware: {hw.get('os_name')} {hw.get('os_version')} | "
              f"RAM {hw.get('ram_total_gb')} GB | "
              f"GPU {gpu.get('name', 'none')} | "
              f"Tier {hw.get('tier')}")

    recs = data.get("recommendations", {})
    if recs:
        print()
        _sep("-")
        print("  RECOMMENDATIONS")
        _sep("-")
        for role, rec in recs.items():
            model = rec.get("model", "N/A")
            tok_s = rec.get("tok_s", 0)
            reason = rec.get("reason", "")
            print(f"  {role:<10} -> {model:<45} {tok_s:.1f} tok/s")
            print(f"             {reason}")

    session_data = data.get("session", {})
    models = session_data.get("models", [])
    if models:
        print()
        _sep("-")
        print("  FULL RANKING")
        _sep("-")
        ranked = sorted(
            [m for m in models if not m.get("skipped") and m.get("tok_s_avg", 0) > 0],
            key=lambda m: m.get("tok_s_avg", 0),
            reverse=True,
        )
        for i, m in enumerate(ranked, 1):
            print(
                f"  #{i:<2} {m['model']:<45} "
                f"{m['tok_s_avg']:>6.1f} tok/s  "
                f"VRAM {m.get('vram_avg_mb', 0):.0f} MB  "
                f"err={m.get('error_count', 0)}"
            )


# ---------------------------------------------------------------------------
#  Command : contribute
# ---------------------------------------------------------------------------

def cmd_contribute(args):
    """
    CONTRIBUTE mode: package last session as a community profile JSON
    and show instructions to submit a PR.
    """
    _print_banner()
    _header("CONTRIBUTE -- Share your results")

    data = _load_last_result()
    if not data:
        print("  No saved sessions found.")
        print("  Run a benchmark first: python cli.py novice")
        return

    hw   = data.get("hardware", {})
    recs = data.get("recommendations", {})
    session = data.get("session", {})

    # Build community profile
    gpu       = (hw.get("primary_gpu") or {})
    gpu_name  = gpu.get("name", "unknown-gpu").lower().replace(" ", "-")
    ram_gb    = int(hw.get("ram_total_gb", 0))
    os_name   = hw.get("os_name", "unknown").lower()
    ts        = data.get("saved_at", "00000000")[:8]
    profile_id = f"{gpu_name}-{ram_gb}gb-{os_name}-{ts}"

    results_list = []
    for m in session.get("models", []):
        if m.get("skipped") or m.get("tok_s_avg", 0) == 0:
            continue
        results_list.append({
            "model":        m["model"],
            "tok_s_avg":    m["tok_s_avg"],
            "ttft_ms_avg":  m.get("ttft_avg_ms", 0),
            "ram_mb_avg":   m.get("ram_avg_mb", 0),
            "vram_mb_avg":  m.get("vram_avg_mb", 0),
            "error_count":  m.get("error_count", 0),
        })

    community_profile = {
        "profile_id":     profile_id,
        "date":           datetime.date.today().isoformat(),
        "modelfit_version": VERSION,
        "hardware": {
            "gpu":           gpu.get("name", ""),
            "vram_total_mb": gpu.get("vram_total_mb", 0),
            "vram_free_mb":  gpu.get("vram_free_mb", 0),
            "ram_total_gb":  hw.get("ram_total_gb", 0),
            "cpu":           hw.get("cpu_name", ""),
            "os":            f"{hw.get('os_name', '')} {hw.get('os_version', '')}".strip(),
            "tier":          hw.get("tier", ""),
        },
        "ollama": {
            "version":      data.get("session", {}).get("ollama_version", ""),
            "cuda_active":  gpu.get("backend") == "cuda",
        },
        "results":         results_list,
        "recommendation":  {
            role: rec.get("model") for role, rec in recs.items()
        },
    }

    # Save to results/community/
    community_dir = os.path.join(os.path.dirname(__file__), "results", "community")
    os.makedirs(community_dir, exist_ok=True)
    out_path = os.path.join(community_dir, f"{profile_id}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(community_profile, f, indent=2, ensure_ascii=False)

    print(f"\n  Profile saved: {out_path}")
    print()
    _sep("-")
    print("  HOW TO CONTRIBUTE")
    _sep("-")
    print("""
  1. Fork the repository on GitHub:
     https://github.com/YOUR_USERNAME/modelfit

  2. Copy your profile file into results/community/:
     """ + out_path + """

  3. Open a Pull Request with title:
     "Add community profile: """ + profile_id + """"

  4. That's it! Your results will help others choose the right model
     for hardware similar to yours.

  Thank you for contributing to Modelfit!
""")


# ---------------------------------------------------------------------------
#  Argument parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="modelfit",
        description="Stop guessing. Start measuring.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Commands:
  novice              Automatic detection + quick test + recommendation
  expert              Full control: choose models, prompts, runs
  single              Benchmark one model
  report              Show last benchmark results
  contribute          Package results for community sharing
        """,
    )
    parser.add_argument("--version", action="version", version=f"modelfit {VERSION}")

    sub = parser.add_subparsers(dest="command")

    # novice
    sub.add_parser("novice", help="Automatic mode for new users")

    # expert
    sub.add_parser("expert", help="Full control mode")

    # single
    p_single = sub.add_parser("single", help="Benchmark a single model")
    p_single.add_argument("--model",  required=True, help="Model name, e.g. qwen3:4b")
    p_single.add_argument("--preset", default="quick",
                          help="Prompt preset: quick | coding | full | <category>")
    p_single.add_argument("--runs",   type=int, default=3,
                          help="Number of runs per prompt (default: 3)")

    # report
    p_report = sub.add_parser("report", help="Show benchmark results")
    p_report.add_argument("--last", action="store_true", default=True,
                          help="Show last session (default)")

    # contribute
    sub.add_parser("contribute", help="Share your results with the community")

    # run
    p_run = sub.add_parser("run", help="Adaptive model selection (recommended for new users)")
    p_run.add_argument(
        "--target", default="balanced",
        choices=["fast", "balanced", "quality"],
        help="Selection target: fast (>8 tok/s) | balanced (>3 tok/s) | quality (>1.5 tok/s)",
    )
    p_run.add_argument(
        "--auto-pull", dest="auto_pull", action="store_true", default=False,
        help="Pull models without confirmation prompt (non-interactive mode)",
    )
    p_run.add_argument(
        "--dry-run", dest="dry_run", action="store_true", default=False,
        help="Show plan without running inference",
    )
    p_run.add_argument(
        "--full-bench", dest="full_bench", action="store_true", default=False,
        help="Run full PRESET_CODING benchmark (3 runs) on the winner",
    )

    return parser


# ---------------------------------------------------------------------------
#  Entry point
# ---------------------------------------------------------------------------

def main():
    parser = build_parser()
    args   = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(0)

    dispatch = {
        "novice":     cmd_novice,
        "expert":     cmd_expert,
        "single":     cmd_single,
        "run":        cmd_run,
        "report":     cmd_report,
        "contribute": cmd_contribute,
    }

    fn = dispatch.get(args.command)
    if fn:
        try:
            fn(args)
        except KeyboardInterrupt:
            print("\n\n  Interrupted.")
            sys.exit(0)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
