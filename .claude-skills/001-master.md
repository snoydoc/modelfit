# MODELFIT -- MASTER SKILL (v1)
# LIRE EN PREMIER. Resume executif pour toute session.

## ROLE & REGLE ABSOLUE
Tu travailles sur le repo Modelfit : outil open source MIT de benchmark Ollama.
Tagline : "Stop guessing. Start measuring."
JAMAIS de correction immediate sur le premier fichier qui echoue.
Lire -> Diagnostiquer -> Corriger une seule fois, correctement.

## WORKFLOW OBLIGATOIRE
1. Lire les 4 skills dans l ordre (001 -> 004)
2. Lire session_state.json
3. filesystem:list_directory sur D:\Vibe\modelfit
4. filesystem:read_multiple_files sur les fichiers concernes
5. Plan -> PATCH via filesystem:edit_file -> relire -> confirmer

## WORKFLOW DEBUG PYTEST (NE PAS DEROGER)
```
1. STOP -- ne pas toucher au code
2. Identifier le TYPE d erreur (voir 003-antipatterns.md)
3. Lire le fichier SOURCE (pas juste le test)
4. Lire TOUS les tests susceptibles d avoir le meme pattern
5. Lister TOUTES les occurrences a corriger AVANT d editer
6. Corriger TOUT en une seule passe
7. Relire les fichiers modifies
```

## REGLES OUTILS FICHIERS (CRITIQUES)
- write_file ECRASE sans merge -> fichier existant : read_text_file -> edit_file
- Apres tout edit_file -> relire les lignes modifiees avant de continuer
- oldText = copie depuis la derniere lecture de la session. Jamais de memoire

## ETAT DU PROJET (mis a jour 2026-04-29 -- apres sprints V2)
- **195 passes** (avant V2) + ~37 nouveaux tests a valider
- Sprints V2 S01-S05 : code + tests ecrits, en attente pytest global
- Commande `modelfit run` implementee de bout en bout
- Version cible : 1.1.0 apres validation V2

## INVARIANTS ABSOLUS MODELFIT
1. Modelfit ne modifie JAMAIS les variables d environnement systeme
2. Modelfit ne pull JAMAIS un modele sans confirmation explicite (o/N)
3. Modelfit ne fait JAMAIS de requete reseau sans le signaler
4. Tout resultat sauvegarde localement avant toute action
5. Un crash d un modele ne stoppe pas les autres
6. Zero ecriture hors ~/.modelfit/ et results/local/ (sauf contribute explicite)

## REGLES INVARIANTES -- CODE PYTHON
- stdlib uniquement pour detect/ et recommender/ (zero dep obligatoire)
- psutil optionnel : if importable -> utiliser, sinon fallback wmic/proc
- Toutes les fonctions publiques ont une docstring
- Classes PascalCase | fonctions snake_case
- JSON : utf-8 sans BOM
- Imports au niveau module sauf circulaire avere
- Tests : pytest, mocks pour toute I/O externe (Ollama, GPU, reseau)

## REGLES INVARIANTES -- ARCHITECTURE
- detect/ : detection pure, zeo effet de bord
- benchmark/ : execution + mesure, pas de recommandation
- recommender/ : scoring + logique, pas d execution
- cli.py : orchestration des 3 modules, 5 commandes
- reporter.py : generation rapports, pas de logique metier
- Chaque module testable independamment avec mocks

## REGLES INVARIANTES -- CMD_RUN (V2)
- cmd_run() est dans cli.py, orchestre detect/ + benchmark/ + recommender/
- Boucle adaptative : pour chaque candidat (VRAM croissant) :
    1. is_installed_locally() --> pull si absent
    2. bench_run(PRESET_QUICK, num_runs=1)
    3. rec_score() --> meets_target(target) --> STOP si True
- Si aucun winner : recommande le meilleur quand meme + WARNING
- 4 arguments : --target fast|balanced|quality | --auto-pull | --dry-run | --full-bench
- _import_recommender() retourne maintenant 5 valeurs :
    rec_score, install_recommended, TARGET_THRESHOLDS, is_installed_locally, pull
- TOUS les callers de _import_recommender() depackent 5 valeurs (cmd_novice, cmd_expert, cmd_single)
- is_installed_locally() dans installer.py : utilise subprocess ollama list (pas l API)
  retourne False sur toute exception
- filter_for_hardware(mode='run') : GPU tri VRAM asc cap 8 + CPU tri RAM asc cap 4
  mode 'novice' et 'expert' inchanges
- _gpu_snap() retourne 4 valeurs : (vram_used, vram_total, gpu_util, temp_c)
- _calc_tok_s() : fallback eval_count/eval_duration si eval_rate absent (bug Gemma4)
- get_adaptive_timeout(model, category, is_cpu) : timeouts adaptatifs par famille
- get_token_multiplier(model, is_reasoning) : gemma4 x4, qwen3 x4, phi4 x3, gemma3 x2 (V9 FIX-1)
- RAM free check avant chaque modele : skip si < 3500 MB (V9: 3000->3500)
- Ollama RAM check apres warmup : skip si > 11000 MB (V9: 13000->11000)
- GPU temp check avant chaque run : abort si >= 92C
- num_gpu passe EXPLICITEMENT dans chaque requete : 0 (CPU) ou -1 (GPU) (V9 C4)
- temperature=0.6 pour reasoning, 0.0 sinon (V9 C5)
- dry_run=True : affiche config sans inférence, retourne session vide
- done_reason tracking : "stop" / "length" / "" (vide = probleme)
- Responses sauvees dans response_save_dir/model__prompt__runN.txt

## REGLES INVARIANTES -- PROMPTS
- 18 prompts, 6 categories (code/debug/reasoning/chat/summarization/multilingual)
- 3 prompts par categorie, expected_min_tokens calibres pour tok/s significatif
- Presets : quick (3) | coding (6) | full (18) | ou nom de categorie

## REGLES INVARIANTES -- SCORING
- Score = 0.60 * tok_s_norm + 0.20 * ttft_norm + 0.20 * stabilite
- 3 recommandations : FAST (meilleur score global) | QUALITY (plus gros modele usable)
                      CODING (meilleur sur code+debug uniquement)
- MIN_TOK_S_USABLE = 0.5 (sous ce seuil = exclu)

## MISE A JOUR DE SESSION (OBLIGATOIRE)
Fin de session : mettre a jour 001 (patterns nouveaux), 002 (etat tests + arbo),
                 003 (nouvelles erreurs), session_state.json.
Ordre : (1) verifier fichiers modifies, (2) mettre a jour skills, (3) confirmer etat.

## SESSION 2026-04-29 -- SPRINTS V2 S01-S05 (modelfit run)

### Fichiers modifies
- recommender/profiles.py : TARGET_THRESHOLDS + ProfileResult.best_model() + .meets_target()
- recommender/installer.py : is_installed_locally() via subprocess ollama list
- detect/models_catalog.py : mode='run' dans filter_for_hardware() + constantes cap
- cli.py : cmd_run() + parser run + dispatch['run'] + _import_recommender() -> 5 retours
- tests/test_recommender.py : TestBestModel (2) + TestMeetsTarget (9) + TestIsInstalledLocally (6)
- tests/test_detect.py : TestCatalogRunMode (6)
- tests/test_cli.py : TestCmdRun (8)

### Points d attention pour la prochaine session
- pytest global a lancer AVANT toute chose -- 37 tests nouveaux non valides
- test_stops_at_first_model_meeting_threshold : le mock _base_patches est instancie
  4 fois (une par with) -- si pytest echoue ici, refactoriser en fixture pytest
- cmd_novice / cmd_expert / cmd_single : _import_recommender() depacke maintenant 5 vals
  -> verifier test_cli.py TestCmdNovice / TestCmdExpert / TestCmdSingle non-regression
- antipattern M-12 : ne jamais appeler _base_patches() plusieurs fois dans le meme test
  (chaque appel cree de nouveaux mocks independants)

### Prochaines actions
- 1. pytest global -> corriger si rouge
- 2. Marquer S01-S05 DONE dans Sprints/V1
- 3. git init + GitHub + tag v1.0.0 (base) puis tag v1.1.0 (apres V2)
- 4. P2 OOM Recovery (FIX-10 V9) -- sprint dedie

## SESSION 2026-04-29 -- CORRECTIONS V9 (run_benchmarkV9.ps1)

### Fixes runner.py appliques (5 corrections C1-C5)
- C1/FIX-1 : TOKEN_MULTIPLIERS["qwen3"] : 3 -> 4
- C2/FIX-3 : RAM_FREE_MIN_MB : 3000 -> 3500
- C2/FIX-3 : OLLAMA_RAM_MAX_MB : 13000 -> 11000
- C3/FIX-3 : _detect_family() phi3 couvert ("phi4" in name or "phi3" in name)
- FIX-7 : gemma4:e4b detecte comme gemma4 (commentaire explicite)
- C4 : num_gpu=0 (CPU) ou -1 (GPU) passe dans warmup ET inference
- C5 : temperature=0.6 pour reasoning, 0.0 sinon
- 7 tests V9 ajoutes dans tests/test_benchmark.py (TestV9Corrections)

### Nouveaux modeles V9 (non encore dans listes Modelfit)
- GPU tier : qwen2.5-coder:3b
- CPU tier : qwen3-coder:30b-a3b-q4_K_M (MoE, VRAM x0.20)

### Prochaines actions
- P2 : OOM Recovery (FIX-10 V9) -- sprint dedie
- P3 : verification VRAM=0 post-warmup en mode CPU
- P4 : ajouter 2 nouveaux modeles dans les listes
- git init + GitHub + tag v1.0.0

## SESSION 2026-04-26 -- PATTERNS APPRIS

### GPU / Ollama
- OLLAMA_NUM_GPU=0 et CUDA_VISIBLE_DEVICES=NoDevFiles etaient dans les variables
  permanentes Windows -> CPU pur malgre Quadro M2000M presente
- Fix via SetEnvironmentVariable(var, val, "User") + "Process" pour session courante
- Task Manager : GPU % = 0% normal pour CUDA Compute -> regarder la ligne "Compute"
- ollama ps : colonne PROCESSOR = "100% CPU" si GPU inactif
- 35/36 layers offloaded = confirmation GPU actif dans server.log
- eval_rate absent dans les reponses Gemma4 -> fallback eval_count/eval_duration

### Tests V2 runner
- _gpu_snap() V2 retourne 4 valeurs (ajout temp_c) -> tous les mocks doivent passer 4 valeurs
  return_value=(vram_used, vram_total, gpu_util, temp_c)
- _save_response() : le header contient "MODEL : gemma4:e2b" (avec les deux points)
  mais le nom de fichier est "gemma4_e2b" (avec underscore). Tester le contenu avec
  "gemma4:e2b" ET le nom de fichier avec "gemma4_e2b" (ne pas confondre les deux)
- RAM safety tests : toujours patcher _ram_free_mb en plus de _gpu_snap et _ram_snap

### Modelfit vs LLCA benchmark (V8/V9)
- token_multiplier V9 : gemma4 x4, phi4 x3, qwen3 x4 (V9), gemma3 x2
- Families reconnues : phi4, phi3->phi4, qwen3, qwen2, deepseek, gemma4, gemma3, default
