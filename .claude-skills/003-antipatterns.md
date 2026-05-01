# MODELFIT -- ANTI-PATTERNS & ERREURS CONNUES (v1)
# Lire si des tests echouent ou si une session precedente a laisse des fichiers corrompus.

---

## REGLE FONDAMENTALE

> Le rythme "erreur pytest -> correction rapide" desactive le jugement.
> Chaque correction semble simple. Aucune ne l est vraiment.

Workflow obligatoire avant toute correction :
1. Identifier le TYPE d erreur (M-01 a M-10 ci-dessous)
2. Scanner TOUS les fichiers de test pour le meme pattern
3. Lister TOUTES les occurrences a corriger
4. Corriger TOUT en une seule passe
5. Ne PAS relancer pytest entre deux corrections partielles du meme pattern

---

## ERREURS OUTILS FICHIERS

### M-O-01 -- write_file sur fichier existant sans lecture prealable
Symptome : contenu ecrase, code perdu.
Regle : fichier existant -> read_text_file d abord, puis edit_file.
write_file sur existant = INTERDIT sauf relecture complete dans la meme session.

### M-O-02 -- oldText perime apres modification
Symptome : patch au mauvais endroit, syntaxe cassee.
Regle : oldText doit venir de la DERNIERE lecture de la session (pas de memoire).
Apres tout edit_file -> relire les lignes modifiees avant de continuer.

---

## ERREURS PYTEST -- MODELFIT SPECIFIQUES

### M-01 -- _gpu_snap() retourne 4 valeurs, pas 3
Symptome : ValueError: not enough values to unpack (expected 4, got 3)
Cause : V2 de _gpu_snap() retourne (vram_used, vram_total, gpu_util, temp_c).
Les anciens mocks passaient return_value=(500, 4096, 30) -- 3 valeurs.
Correction : tous les mocks de _gpu_snap doivent passer 4 valeurs :
  patch("benchmark.runner._gpu_snap", return_value=(500, 4096, 30, 55))
Fichiers concernes : tests/test_benchmark.py -- TestRunnerSmoke (4 tests)
Regle : a chaque ajout de valeur de retour a _gpu_snap, scanner tous les mocks.

### M-12 -- _base_patches() appele plusieurs fois dans le meme test
Symptome : mocks independants entre les 'with' -> comportements incoherents
Cause : chaque appel a _base_patches() cree de nouveaux MagicMock()
Deux appels dans le meme test -> deux instances differentes -> le patch
applique par le premier 'with' n'est pas celui lu par le second.
Correction : appeler _base_patches() UNE SEULE fois, stocker la liste,
puis unpacker avec *patches ou utiliser une fixture pytest.
Pattern correct :
patches = _base_patches(candidates, result)
with patches[0], patches[1], patches[2], patches[3], patches[4]:
cmd_run(...)
Pattern INTERDIT :
with _base_patches(...)[0], _base_patches(...)[1], ...  <- 5 appels, 5 instances

### M-13 -- _import_recommender() depacke 2 valeurs (ancienne signature)
Symptome : ValueError: too many values to unpack (expected 2)
Cause : _import_recommender() retourne maintenant 5 valeurs depuis V2 :
rec_score, install_recommended, TARGET_THRESHOLDS, is_installed_locally, pull
Correction : mettre a jour TOUS les callers :
rec_score, install_recommended, _t, _i, _p = _import_recommender()
Fichiers concernes : cmd_novice, cmd_expert, cmd_single dans cli.py
Verification : grep '_import_recommender' cli.py -> tous depackent 5 valeurs

### M-11 -- Token multiplier qwen3 : ne pas ecrire x3 (V9 corrige en x4)
Symptome : reponses qwen3 vides ou tronquees meme avec tok_multiplier applique
Cause : V9 a corrige le multiplier qwen3 de 3 a 4 dans TOKEN_MULTIPLIERS.
  Si une session restaure une ancienne valeur x3, les tests TestV9Corrections echouent.
Correction : TOKEN_MULTIPLIERS["qwen3"] = 4 (valeur V9, ne pas reverter)
Verification :
  get_token_multiplier("qwen3:4b", False) == 4
  get_token_multiplier("qwen3:14b", True)  == 8 (4 x2 reasoning)

### M-02 -- _save_response : contenu vs nom de fichier
Symptome : AssertionError: assert 'gemma4_e2b' in '...MODEL : gemma4:e2b...'
Cause : le HEADER du fichier contient "MODEL : gemma4:e2b" (avec deux points).
        Le NOM DU FICHIER contient "gemma4_e2b" (avec underscore).
Correction : tester le CONTENU avec le modele complet ("gemma4:e2b"),
             tester le NOM DE FICHIER avec le modele safe ("gemma4_e2b").
Pattern correct :
  content = files[0].read_text()
  assert "gemma4:e2b" in content     # contenu du header
  assert "gemma4_e2b" in files[0].name  # nom du fichier

### M-03 -- Mocks runner incomplets (RAM free manquant)
Symptome : test bloque ou KeyError dans run()
Cause : run() appelle _ram_free_mb() en debut de boucle (RAM safety gate).
        Les tests qui mockent seulement _gpu_snap et _ram_snap oublient _ram_free_mb.
Correction : ajouter patch("benchmark.runner._ram_free_mb", return_value=16000)
             dans TOUS les tests qui appellent run() directement.
Valeur par defaut suggeree : 16000 (16 GB libres -> gate passe toujours)

### M-04 -- Test no-command ne leve pas SystemExit
Symptome : Failed: DID NOT RAISE <class 'SystemExit'>
Cause : le test contenait du code mort dans le bloc with pytest.raises.
        main() avec argv=[] -> print_help() -> sys.exit(0) -- mais le test
        ne patchait pas sys.argv et n appelait pas main().
Correction : patcher sys.argv puis appeler main() :
  with patch("sys.argv", ["modelfit"]):
      with pytest.raises(SystemExit) as exc:
          C.main()
  assert exc.value.code == 0

### M-05 -- saved_at tronque dans les tests de load_last_result
Symptome : AssertionError: assert '20260426' in 'session_2026042'
Cause : le test construisait saved_at = name[:15] sur "session_20260426.json"
        -> "session_2026042" (tronque a 15 chars).
Correction : construire des valeurs saved_at explicites et completes :
  data = {"saved_at": "20260426_000000", ...}
  (tmp_path / "session_20260426_000000.json").write_text(json.dumps(data))

### M-06 -- Token multiplier teste sans reasoning flag
Symptome : AssertionError sur get_token_multiplier(model, is_reasoning=False)
Cause : is_reasoning=True double le multiplicateur. Tester les deux etats.
Verification : get_token_multiplier("gemma4:e2b", False) = 4
               get_token_multiplier("gemma4:e2b", True)  = 8

### M-07 -- Adaptive timeout : is_cpu change le resultat
Symptome : assert get_adaptive_timeout(..., is_cpu=False) == expected
           mais is_cpu=True retournerait une valeur differente.
Regle : les tests de timeout doivent specifier explicitement is_cpu=True ou False.
        Le _gpu_default (CPU=False) est generalement plus bas que _cpu_default.

### M-08 -- catalog filter : NOVICE cap a 20 modeles
Symptome : len(result) > 20 dans un test novice
Cause : filter_for_hardware en mode novice plafonne a MAX_NOVICE_CANDIDATES=20.
        Un test qui cree 50 modeles tous compatibles en obtient seulement 20.
Correction : assert len(result) <= 20 (pas == 50)

### M-09 -- HTML report : pas de scripts externes
Symptome : un test verifie "cdn." in html et echoue parce que c est present
Cause : generate_html() ne doit JAMAIS inclure de ressources externes (auto-contenu).
Regle : vérifier periodiquement qu aucun lien cdn ne s est glisse dans reporter.py.
        assert "cdn." not in html
        assert '<script src' not in html

### M-10 -- RunnerConfig.dry_run : session retournee est vide
Symptome : AssertionError: assert len(session.models) > 0 en mode dry_run
Cause : dry_run=True est documente pour retourner une session avec models=[].
        C est le comportement attendu -- ne pas tester le contraire.
Verification correcte :
  session = run(config_with_dry_run=True)
  assert session.models == []  # correct
  assert isinstance(session, BenchmarkSession)  # correct

---

## CHECKLIST AVANT CHAQUE ECRITURE FICHIER

```
[ ] Fichier dans D:\Vibe\modelfit -> filesystem:edit_file ou write_file (MCP uniquement)
[ ] Fichier existant -> read_text_file d abord, JAMAIS write_file direct
[ ] oldText tire de la derniere lecture de cette session (pas de memoire)
[ ] Unicite de oldText verifiee dans le fichier
[ ] Apres edition -> relu les lignes modifiees avant de continuer
```

## CHECKLIST AVANT CHAQUE CORRECTION PYTEST

```
[ ] Type d erreur identifie (M-01 a M-10)
[ ] TOUS les fichiers de test scannes pour le meme pattern
[ ] TOUTES les occurrences listees avant d en corriger une seule
[ ] Correction en une seule passe (multi-edits dans la meme reponse)
[ ] _ram_free_mb mocke dans TOUS les tests qui appellent run()
[ ] _gpu_snap mocke avec 4 valeurs dans TOUS les tests runner
[ ] pytest non relance entre deux corrections partielles du meme pattern
```
