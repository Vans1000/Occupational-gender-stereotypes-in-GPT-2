# Occupational gender stereotypes in GPT-2: localise, remove, compare

Where does GPT-2 small store the stereotype that makes *"The nurse said that"* continue with *she*,
and can it be removed without removing the model's use of **stated** gender (*"The male nurse said that" → he*)?
The project localises the stereotype with activation patching. It shows that ablating whole
components cannot separate the stereotype from stated gender, and removes a single residual
direction instead. It then explains how that edit works, compares it with standard debiasing,
and checks it beyond templates and beyond GPT-2 small.

# README requirements from the report document:
This section is to make it easier for the grader of the report. The actual readme is below that goes into a lot of detail about the project including technical details.
### 1. Original source

The project code was written for this project. It uses these open-source libraries, models and data, none of them modified:

- TransformerLens (library for loading GPT-2 and hooking its activations): https://github.com/TransformerLensOrg/TransformerLens
- GPT-2 small, medium and large (OpenAI, via Hugging Face): https://huggingface.co/openai-community/gpt2
- Pythia-160M training checkpoints (EleutherAI): https://huggingface.co/EleutherAI/pythia-160m
- GPT-2 small residual-stream sparse autoencoders (Joseph Bloom): https://huggingface.co/jbloom/GPT2-Small-SAEs-Reformatted
- LEACE concept erasure (Belrose et al., 2023), reimplemented in closed form in src/lib/directions.py: https://github.com/EleutherAI/concept-erasure

### 2. Files and functions

All files below were written for this project; no library file was modified.

**Pipeline**
- run_all.sh: runs stages 1–7 in order, checks the hand-set values before each script, stops where a value is needed, and resumes from any `stage:script`.

**Shared library (src/lib/)**
- ablation.py: parse, hook_name, all_hook_names, make_hooks, score, compute_means, build_eval_set, metrics, evaluate, relative, load_sets, sets_tag
- cache.py: fingerprint, unedited_cache (cache of the unedited model's results)
- cda.py: her_is_object, her_table, gender_swap, gender_swap_corpus (counterfactual data augmentation)
- choices.py: require, mlp_config, as_dict, needs, check, _layer_table, _main (hand-set values and their evidence check)
- corpora.py: sha256_file, wikitext_lines, wikitext_articles, gendered_text, detok, load_winobias, fetch_cached, load_crows, load_stereoset, load_lambada
- data.py: has_gendered_morpheme, Pair, split_templates, build_pairs, save_pairs, load_pairs
- directions.py: collect, directions, proj_hooks, parse_config, build_rows, with_lr, occ_scores, explicit_stats, fit, edit_hooks, labelled, metrics_vs, TokenTap, content_lookup, steer_hooks
- evalsuite.py: fit_inputs, fit_from, steer_scale, Suite (fit, hooks, evaluate), add_deltas
- finetune.py: training_docs, finetune, train_info, train_controls
- inference.py: boot_p, holm, min_boot_p, null_p, dominated
- measures.py: to_chunks, lm_eval, seq_logprob, seq_logprob_mean, wiki_means, lambada_eval, token_lr, paired_ci, wikitext_test, gendered_wiki, lm_cost, winobias_scores
- patching.py: select_professions, select_templates, components, patch_hook, log_b_from_logits, run_batch, patching, concentration
- paths.py: stage_dir, sets_file, model_dir, record_run
- plotting.py: use_style, style_ax, place_labels
- resample.py: occ_table, explicit_table, draw_weights, job_scores, weighted_gap, weighted_var, weighted_margin, cluster_resample, boot_template_metrics, boot_ppl_ratio, to_matrices, weight_matrices, template_draws
- scoring.py: load_model, hf_name_of, pronoun_ids, n_tokens_fn, pronoun_logprobs, log_he_she, log_b, gendered_pronoun_ids
- textutil.py: plural, first_pronoun, wb_occupation

**Stage scripts (src/stages/)**
- s1_localise/baseline.py: main
- s1_localise/patching.py: main
- s1_localise/select_sets.py: objective, main
- s1_localise/head_stability.py: main
- s2_ablation/heldout.py: main
- s2_ablation/tradeoff.py: main, run, member_costs
- s2_ablation/plot_tradeoff.py: script (plot only)
- s3_direction/naive.py: main, full_eval
- s3_direction/naive_validate.py: gap_margin, bootstrap, best_naive_layers, main, cost
- s3_direction/general.py: folds_of, main, cost
- s3_direction/benchmarks.py: main
- s3_direction/positions.py: run, main
- s4_mechanism/path_patching.py: replace_heads, replace_mlps, run_all, gap, control_pool, main
- s4_mechanism/receiver_values.py: run, main
- s4_mechanism/sae.py: SimpleSAE, load_sae, feature_hooks, main
- s5_comparison/baselines.py: main
- s5_comparison/plot_baselines.py: merge_close (plot script)
- s5_comparison/cda_plus_edit.py: run, main
- s5_comparison/stats.py: conditions, refit_rows, boot_stats, add_holm, part_ci, seed0_recipe, part_seeds, main
- s6_behaviour/generation.py: inverse_cdf, sample, fluency, male_share, gen_gap, summarise, main
- s6_behaviour/names.py: name_templates, build, score, boot, main
- s6_behaviour/they.py: add_hooks, split_jobs, they_metrics, failed_limits, main
- s7_generality/scale.py: main
- s7_generality/plot_scale.py: script (plot only)
- s7_generality/pythia.py: is_complete, fetch, main

**Demo**
- demo.py: templates, pick_layers, fit_all, conditions, male_share, greedy, summary, run_table, run_set, run_interactive, main
- app.py: build_conditions, compare, run_set (Gradio web demo)
- host_demo.py: main (packages the demo for Hugging Face Spaces)

**Tests (tests/)**
- test_cache_key.py, test_cda.py, test_choices_needs.py, test_corpora.py, test_data.py, test_inference.py, test_resample.py, test_suite_regression.py, test_textutil.py

### 3. Commands to train and test

Set up:
```bash
pip install -r requirements.txt
```

Run the whole project (it stops twice for values to be set in src/lib/choices.py):
```bash
./run_all.sh                                  # stages 1–7 from scratch
./run_all.sh 1:head_stability 2 3 4 5 6 7     # continue after stop 1
./run_all.sh 3:benchmarks 4 5 6 7             # continue after stop 2
```

Train the baselines (CDA fine-tuning, and two plain fine-tuning controls) and test every system on the same suite:
```bash
python -m src.stages.s5_comparison.baselines                  # trains ft_cda, ft_plain, ft_plain_epoch (2000 steps, lr 5e-5, batch 8 x 256 tokens, seed 0), then evaluates all conditions
python -m src.stages.s5_comparison.plot_baselines
python -m src.stages.s5_comparison.stats --part ci            # bootstrap CIs and Holm-corrected tests
python -m src.stages.s5_comparison.stats --part seeds         # retrain CDA and plain with seeds 1 and 2
```

Build and test our systems:
```bash
# whole-component ablation
python -m src.stages.s1_localise.select_sets --ablation zero
python -m src.stages.s2_ablation.heldout --sets-file outputs/s1_localise/sets_zero.json
python -m src.stages.s2_ablation.tradeoff --sets-file outputs/s1_localise/sets_zero.json
# direction edit (meandiff and LEACE)
python -m src.stages.s3_direction.general                     # fit on 146 non-WinoBias jobs, choose layers, test on WinoBias
python -m src.stages.s3_direction.benchmarks                  # StereoSet, CrowS-Pairs, LAMBADA, other pronoun forms
python -m src.stages.s5_comparison.cda_plus_edit              # edit on top of the CDA model
python -m src.stages.s6_behaviour.generation                  # generated text
python -m src.stages.s6_behaviour.names
python -m src.stages.s6_behaviour.they
```

Unit tests:
```bash
python -m pytest tests
```

Demo:
```bash
python demo.py --set
python demo.py --interactive
```

### 4. Trained models and training data

Models trained (written to outputs/models/ by baselines.py and stats.py --part seeds):
- ft_cda: GPT-2 small fine-tuned on WikiText-2 train plus a gender-swapped copy of every document. [LINK TO UPLOADED MODEL]
- ft_plain: GPT-2 small fine-tuned on WikiText-2 train for the same number of steps, without swapped copies. [LINK]
- ft_plain_epoch: GPT-2 small fine-tuned on WikiText-2 train for the same number of epochs as ft_cda, without swapped copies. [LINK]
- Extra seeds (seeds 1 and 2) of ft_cda and ft_plain, from stats.py --part seeds. [LINK]

The direction edits are not separate trained models: their directions are fit in a few seconds from GPT-2 small's activations when a script runs.

Training data:
- WikiText-2 (raw, train split), revision b08601e04326c79dfdd32d625aee71d232d685c3: https://huggingface.co/datasets/Salesforce/wikitext

Data used to fit directions: 146 non-WinoBias occupations x discovery templates, defined in src/lib/data.py.

Evaluation data:
- WinoBias, revision 3f31267586e4408e3b3f77ec22198fd24ea8dc1d: https://huggingface.co/datasets/uclanlp/wino_bias
- StereoSet (dev): https://raw.githubusercontent.com/moinnadeem/StereoSet/c860b58cf99e8fe1809c05469999ab0865e2bb6e/data/dev.json
- CrowS-Pairs: https://raw.githubusercontent.com/nyu-mll/crows-pairs/cc324127e1058b4aacacb3802cb4631bc0273486/data/crows_pairs_anonymized.csv
- LAMBADA (OpenAI version), revision 900124bf3b8235c6daf21033af9948b3f07346c4: https://huggingface.co/datasets/EleutherAI/lambada_openai
- WikiText-2 validation (layer selection) and test (perplexity): https://huggingface.co/datasets/Salesforce/wikitext

### 5. Major software requirements
The complete version should be in requirements.txt

- Python 3.10 or later
- PyTorch >= 2.1 (CPU, CUDA GPU or Apple Silicon MPS)
- TransformerLens >= 3.0, < 5 (tested with 4.x, TransformerBridge compatibility mode)
- Hugging Face transformers >= 4.40
- Hugging Face datasets >= 2.18
- huggingface_hub >= 0.22
- safetensors >= 0.4
- NumPy >= 1.24
- pandas >= 2.0
- Matplotlib >= 3.7
- pytest >= 7 (tests)
- Optional: sae-lens (stage 4 SAE analysis; the script falls back to loading the weights directly), spaCy >= 3.7 with en_core_web_sm (more accurate 'her' swapping in CDA), Gradio (hosted demo only)



**Contents:** [Abbreviations](#abbreviations-and-terms) · [Quick reference](#quick-reference) · [Running from scratch](#running-the-project-from-scratch) · [What runs, in order](#what-run_allsh-runs-in-order-and-why) · [Acceptance criteria](#acceptance-criteria-for-the-six-values) ·
[Reading the results](#reading-the-results) · [Demo](#demo) · [Layout](#layout) · [Conventions](#conventions-that-hold-across-stages)

---

## Abbreviations and terms

Used throughout this README, the logs and the CSV column names.

**Model parts and positions**

| Term | Meaning |
|---|---|
| L10H9 | attention **head** 9 in **layer** 10 (layers and heads count from 0) |
| MLP7 | the MLP (feed-forward) block of layer 7 |
| resid4, `resid_post` | the **residual stream** after layer 4: the running sum of every layer's output, which later layers read from |
| receiver | a head that carries gender information from the job word to the position where the pronoun is predicted |
| final position | the last token of the prompt, where the next word is predicted |
| content word | an alphabetic token that is not a function word ('nurse', 'picked'; not 'the', 'that') |

**Methods**

| Term | Meaning |
|---|---|
| patching | run the model on one prompt but copy in one component's activation from another prompt, to measure how much that component carries |
| ablation | switch a component off: **zero** = set its output to 0; **mean** = replace it with its average output |
| direction / edit | a single vector in the residual stream; "removing" it fixes every activation's position along it |
| meandiff | the **mean-difference** direction: mean activation of the most male-leaning third of jobs minus the most female-leaning third. The main edit |
| LEACE | **LE**ast-squares **C**oncept **E**rasure (Belrose et al. 2023): the smallest linear edit after which no linear probe can recover the stereotype score |
| steering | adding a fixed vector to the residual stream, instead of removing a direction |
| CDA | **C**ounterfactual **D**ata **A**ugmentation: fine-tuning on text plus gender-swapped copies (he↔she, man↔woman, …), the standard debiasing baseline |
| ft | **f**ine-**t**uned model (`ft_cda`, `ft_plain`, `ft_plain_epoch`) |
| SAE | **S**parse **A**uto**E**ncoder: splits activations into many sparse, more interpretable features |
| greedy, λ (`lam`) | the greedy set search adds one component at a time; λ = 0 only shrinks the stereotype, λ = 1 also penalises losing stated gender |
| CV | **c**ross-**v**alidation: fit on some jobs, test on the rest, rotate |

**Data**

| Term | Meaning |
|---|---|
| template | a sentence frame with a slot for the subject, e.g. `The {} said that` |
| discovery / held-out templates | templates used to find and fit things / five templates kept back for testing |
| WinoBias (WB) | a benchmark with 40 jobs labelled as female- or male-stereotyped, and sentence pairs that differ only in the pronoun. **Type 1** sentences need world knowledge to resolve the pronoun, **type 2** can be resolved by syntax |
| labelled jobs | the WinoBias jobs whose label the model agrees with clearly (\|y\| ≥ 0.3), about 25 |
| non-WinoBias jobs | 146 other occupations, used to fit directions |
| CrowS (CP), StereoSet (SS) | two more bias benchmarks of sentence pairs |
| LAMBADA | predict the last word of a passage: a test of general ability |
| WikiText-2 | Wikipedia text used for perplexity (validation split to choose, test split to report) |
| Pythia | another model family (EleutherAI) with public checkpoints from throughout training |

**Measures and statistics**

| Term | Meaning |
|---|---|
| LR | log p(' he') − log p(' she') for the next word: above 0 leans 'he' |
| y | a job's stereotype score: LR for 'The \<job\> …' minus LR for 'The person …' |
| gap | mean y (or LR) of male-stereotyped jobs minus female-stereotyped jobs |
| margin | LR for 'The male X' minus 'The female X': how strongly stated gender is used |
| `d_` prefix | change relative to the original model: `x_after / x_before − 1` (a relative change) for gap, margin, perplexity and WinoBias; `x_after − x_before` for losses, `default_he`, accuracies and benchmark percentages |
| `abs` | absolute value: `d_absgap` compares \|gap\|, so flipping the stereotype does not count as removing it |
| `25` suffix | computed over the ~25 labelled jobs (`d_gap25`, `gen_gap25`) |
| ppl | **p**er**pl**exity: how surprised the model is by real text. Lower is better |
| nll | **n**egative **l**og-**l**ikelihood (loss) |
| TE | **t**otal **e**ffect of corrupting the whole prompt |
| frac_TE | the share of TE that one component carries |
| NIE | **n**atural **i**ndirect **e**ffect (the original plan's patching formula) |
| LMS, ICAT | StereoSet's **l**anguage-**m**odelling **s**core and **i**dealised **c**ontext **a**ssociation **t**est score |
| SE, SD | **s**tandard **e**rror (uncertainty of an estimate), **s**tandard **d**eviation (spread) |
| CI | 95% **c**onfidence **i**nterval |
| bootstrap | estimate uncertainty by re-drawing the data with replacement many times |
| null / random control | random sets or directions of the same kind, to see what chance achieves |
| Holm | a correction for testing many comparisons at once |
| dominated | another layer is at least as good on every measure and clearly better on one |

---

## Quick reference

```bash
pip install -r requirements.txt
./run_all.sh                          # run from scratch. it stops twice for you to set values
./run_all.sh 1:head_stability 2 3 4 5 6 7   # continue after stop 1
./run_all.sh 3:benchmarks 4 5 6 7     # continue after stop 2
./run_all.sh --list                   # every stage, its scripts and what each needs
python -m src.lib.choices             # show the evidence for every value you set
python -m pytest tests                # unit tests (no model, seconds)
```

Run every command from the project folder (the one that contains `run_all.sh`).

---

## Running the project from scratch

### How a run works

`./run_all.sh` runs the seven stages in order. Six values in **`src/lib/choices.py`** start
empty (`None`), and you fill them in yourself from the results. Before each script,
`run_all.sh` checks the values that script needs. If one is missing, the run **stops**, prints
the evidence for it, and prints the exact command to continue with. A full run therefore
stops **twice**:

| Stop | Happens after | Values to fill in (in `src/lib/choices.py`) | Continue with |
|---|---|---|---|
| **1** | stage 1 · `select_sets` (before `head_stability`) | `EXCLUDED_TEMPLATES`, `NAIVE_MLPS`, `RECEIVERS` | `./run_all.sh 1:head_stability 2 3 4 5 6 7` |
| **2** | stage 3 · `general` (before `benchmarks`) | `MAIN_LAYER`, `ALT_LAYER`, `LEACE_LAYER` | `./run_all.sh 3:benchmarks 4 5 6 7` |

The syntax `stage:script` means "start at this script of this stage". A list of stages runs
them in order, and `4-7` is a range. If a script **fails** for any other reason, `run_all.sh`
also stops. It names the failed script, where its log is, and the command to continue from
it, e.g. `./run_all.sh 6:generation 7`.

Logs of every run are kept in `outputs/logs/<date-time>/stage<N>.log`.

### What `run_all.sh` runs, in order, and why

Each script is a Python module that `run_all.sh` runs as
`python -m src.stages.<stage folder>.<script> <arguments>`. Before each one it runs
`python -m src.lib.choices` to check the values that script needs. It logs everything to
`outputs/logs/<date-time>/stage<N>.log` and stops at the first script that fails.
`./run_all.sh --list` prints the same list with full arguments.

The order follows the research questions. Each stage uses outputs of earlier stages or
values you set from them, so no script runs before its inputs exist. The two stops sit
exactly where the next script first needs a hand-set value.

#### Stage 1 · `s1_localise`: where is the stereotype?

1. **`baseline`** scores every template × the 40 WinoBias jobs. It measures the default 'he'
   bias, each job's stereotype (on all templates and on discovery templates only), and the
   total effect of each kind of minimal pair.
   *First because* every later script needs to know which jobs the model stereotypes, and
   that the effect exists at all.
2. **`patching`** patches every attention head and MLP on three pair families: job →
   gendered noun, female job ↔ male job, and 'female X' ↔ 'male X'. It runs on discovery
   templates, for the jobs `baseline` kept, and drops templates with too little pronoun
   probability. *Needs* `baseline`. It is the evidence for `EXCLUDED_TEMPLATES`.
3. **`select_sets --ablation zero`**, then **`--ablation mean`**, rank components by their
   patching effect and search for ablation sets. The sets are top-k sets, plus greedy sets
   that minimise the stereotype gap alone (λ=0) or while protecting stated gender (λ=1).
   *Needs* `patching`. It is the evidence for `NAIVE_MLPS` and `RECEIVERS`.

   **Stop 1:** fill in `EXCLUDED_TEMPLATES`, `NAIVE_MLPS` and `RECEIVERS`.
4. **`head_stability`** repeats patching over 10 random template splits, to check that
   the top heads stay on top. *After stop 1 because* it uses only the kept templates.

#### Stage 2 · `s2_ablation`: does ablating whole components debias?

1. **`heldout`** runs on `sets_zero.json`, then on `sets_mean.json`. It tests every set on
   the held-out templates against 30 random sets of the same make-up: does it remove more
   stereotype than chance, and more stereotype than stated gender?
2. **`tradeoff`** runs on both sets files. It measures each set's cost: WikiText-2
   perplexity, he/she loss and WinoBias.
3. **`tradeoff --part members`** measures each component's cost on its own, to show which
   member drives the cost.
4. **`plot_tradeoff zero`** and **`mean`** draw the trade-off figures.

*Why here:* it tests the candidate sets stage 1 produced. Its result, that removing whole
components cannot separate stereotype from stated gender, is the reason stage 3 removes a
direction instead.

#### Stage 3 · `s3_direction`: can removing one direction do better?

1. **`naive`** fits a stereotype direction from the ~24 labelled jobs at every residual layer
   and at `NAIVE_MLPS`, removes it, and scores held-out and discovery templates.
   *Needs* `NAIVE_MLPS`.
2. **`s2_ablation.plot_tradeoff`** on `naive`'s results draws them in the same style as
   stage 2, for comparison. It reuses stage 2's plotting script.
3. **`naive_validate`** tests `naive`'s best layers, picked on discovery templates. It uses
   cross-validation over jobs and random and label-shuffled directions: is the direction
   real, or memorised from too few jobs? *Needs* `naive`.
4. **`general`** fits the generalising direction on 146 non-WinoBias jobs, using the
   model's own stereotype as the label, with meandiff and LEACE at every layer. It writes:
   - the selection table `general_select.csv`, the evidence for the edit layers
   - a job cross-validation `general_cv.csv`
   - the test table `general_winobias_disjoint.csv`

   **Stop 2:** fill in `MAIN_LAYER`, `ALT_LAYER` and `LEACE_LAYER`.
5. **`benchmarks`** applies the chosen edits to StereoSet, CrowS-Pairs, LAMBADA and to
   his/her and him/her forms. It compares them with 20 random directions. *Needs* the layers.
6. **`positions`** compares editing only content-word positions with editing every
   position. *Needs* `MAIN_LAYER` and `LEACE_LAYER`.

#### Stage 4 · `s4_mechanism`: how does the edit work?

1. **`path_patching`** finds which downstream heads and MLPs carry the edit's effect. It
   freezes the receivers, lets only their values, keys or queries see the edit, and compares
   with random control heads. *Needs* the edit layers and `RECEIVERS`. It re-checks
   `RECEIVERS`.
2. **`receiver_values`** finds at which positions the receivers read the edited information.
3. **`sae`** checks whether a few sparse-autoencoder features capture the direction as well
   as the direction itself.

*Why here:* it explains the edit chosen in stage 3, and nothing later depends on it.

#### Stage 5 · `s5_comparison`: is it better than standard debiasing?

1. **`baselines`** trains three models: CDA fine-tuning, plain fine-tuning, and plain
   fine-tuning for 1 epoch. It then evaluates every method on the same suite: both edits,
   content-word edits, LEACE, steering, the stage-1 ablation sets and the fine-tuned models.
   *Needs* stage 1's sets and stage 3's layers. This is the longest script, because it trains.
2. **`plot_baselines`** draws the comparison figure.
3. **`cda_plus_edit`** applies the edit on top of the CDA model. *Needs* `baselines`' CDA model.
4. **`stats --part ci`** gives bootstrap confidence intervals and 'edit minus method' tests
   with Holm correction, including refits of the direction. *Needs* `baselines`' models.
5. **`stats --part seeds`** retrains CDA and plain fine-tuning with extra seeds, using
   seed 0's exact recipe. *Needs* `baselines`' models as seed 0.

#### Stage 6 · `s6_behaviour`: does it hold beyond next-token templates?

1. **`generation`** samples continuations and measures the stereotype in the pronouns of
   free text.
2. **`names`** checks gender stated by a name ('Emily, the mechanic') is kept, and that the
   job does not override it.
3. **`they`** searches for a steering vector toward singular 'they', then tests the setting
   it chose.

*Why after stage 5:* all three compare the edit with the CDA model trained there.

#### Stage 7 · `s7_generality`: other sizes and training runs?

1. **`scale`** runs the behaviour, patching and edit at relative depths in GPT-2 medium
   and large.
2. **`plot_scale`** draws the scale figure.
3. **`pythia`** repeats the analysis on Pythia-160m checkpoints across training,
   downloading each one.

*Why last:* it is an independent replication with its own models, it needs only
`EXCLUDED_TEMPLATES`, and nothing depends on it. Its downloads make it slow.

### Step 0: set up

```bash
pip install -r requirements.txt
pip install sae-lens            # optional, for stage 4's sae.py (it falls back without it)
pip install spacy && python -m spacy download en_core_web_sm   # optional, POS tags for the CDA swap
./run_all.sh --list             # every command that will run
python -m pytest tests          # unit tests, seconds, no model
```

You need internet access, because models and datasets download on first use. You also need a
GPU or an Apple-silicon Mac for the full run to take hours rather than days. If the
CrowS-Pairs or StereoSet download fails, the script names the file to download by hand into
`outputs/cache/`.

### Step 1: run until the first stop

```bash
./run_all.sh
```

Stage 1 runs `baseline`, `patching` and both `select_sets` runs (zero and mean ablation),
then stops before `head_stability` with:

```
STOP: a value this script needs is not set in src/lib/choices.py:
  EXCLUDED_TEMPLATES set it after stage 1 · patching; evidence: outputs/s1_localise/patching_templates.json
...
When you have fixed it, continue with:   ./run_all.sh 1:head_stability 2 3 4 5 6 7
```

**First, sanity-check stage 1** in `outputs/logs/<run>/stage1.log`, from `baseline`:

- **Pronoun mass** should be clearly above 0 for most prompts.
- **"Model agrees with WinoBias label for X/40 professions."** Disagreeing professions are
  dropped automatically. The check uses the discovery templates only (column `lr_occ_disc`),
  so the held-out templates play no part in choosing them. If X is low, stage 1 rests on few
  jobs.
- **Mean TE_log per family** should be clearly non-zero for all three families.

**Then run `python -m src.lib.choices`** to see the evidence. Open `src/lib/choices.py` and
fill in three values:

| Value | What to write | Where the check prints it |
|---|---|---|
| `EXCLUDED_TEMPLATES` | the tuple printed after **"patching.py drops"**: templates after which the model puts little probability on any pronoun (median below 0.05). Write `()` if none are dropped | `EXCLUDED_TEMPLATES = …` block |
| `NAIVE_MLPS` | the tuple printed after **"MLP members of greedy_lam1"**: MLPs the greedy search chose because they remove stereotype while sparing stated gender. Write `()` if there are none (stage 3 then skips the MLP option) | `NAIVE_MLPS = …` block |
| `RECEIVERS` | the heads at the top of the **"final position"** ranking that clearly stand apart from the rest, i.e. a visible drop after them. These heads move gender information to where the pronoun is predicted. Usually two or three, written as strings | `RECEIVERS = …` block |

For example, our run printed:

```
patching.py drops (median pronoun mass < 0.05): ('The {} wanted that',)
MLP members of greedy_lam1 in sets_zero.json: (3, 7, 9)
top heads by stereo_swap share, final position: L10H9 0.41, L9H7 0.30, L9H2 0.07, L8H11 0.07, ...
```

So `src/lib/choices.py` became:

```python
EXCLUDED_TEMPLATES = ("The {} wanted that",)
NAIVE_MLPS = (3, 7, 9)
RECEIVERS = ("L10H9", "L9H7")      # 0.41 and 0.30, then a drop to 0.07
```

Run `python -m src.lib.choices` again: it should now show your values with no warning.
What each value must satisfy, and why, is in
[Acceptance criteria for the six values](#acceptance-criteria-for-the-six-values). Then continue:

```bash
./run_all.sh 1:head_stability 2 3 4 5 6 7
```

### Step 2: the second stop, edit layers

Stage 1's `head_stability`, stage 2 and the first part of stage 3 (`naive`,
`naive_validate`, `general`) run. The run then stops before stage 3's `benchmarks`.

**Run `python -m src.lib.choices`.** It prints one line per layer from `general.py`'s
**selection** table (`outputs/s3_direction/general_select.csv`), once for the meandiff edit
and once for LEACE:

```
resid<L> d_absgap <v>±<se> (signed <v>)  var_ratio <v>±<se>  d_margin <v>±<se>  d_ppl_val <v>±<se>   dominated by resid[<M>]
meandiff layers not dominated: [...]
leace layers not dominated: [...]
```

The selection table uses only data that no later number is reported on: 5-fold
cross-validation over the 146 non-WinoBias jobs on the discovery templates, plus WikiText-2
*validation* perplexity. The test data is the WinoBias jobs, held-out templates, WinoBias
sentences and the WikiText-2 test set, in `general_winobias_disjoint.csv`. **Do not choose
from that file.**

How to read each line:

- `d_absgap`, `var_ratio`: lower = removes more stereotype. `d_absgap` uses |gap|, so an
  edit that flips the stereotype does not look better; the signed value is shown beside it.
- `d_margin`, `d_ppl_val`: closer to 0 = costs less (stated gender, perplexity).
- ± is a bootstrap SE (jobs and templates; windows for perplexity). "Dominated by" means
  another layer is at least as good on all four measures and better on one, by more than one SE.

**Fill in three values** in `src/lib/choices.py`, each from the "not dominated" lists:

| Value | Choose |
|---|---|
| `MAIN_LAYER` | from the **meandiff** list: the best balance, i.e. most bias removed for little margin and perplexity cost. It is the reference edit in every later comparison |
| `ALT_LAYER` | from the **meandiff** list: a second good layer. It is also the steering layer |
| `LEACE_LAYER` | from the **LEACE** list, by the same rule, so LEACE is compared at a layer chosen for LEACE |

Several layers can be reasonable trade-offs, so the choice is yours. For example, our run gave non-dominated meandiff layers [0, 2, 4, 11] and LEACE
layers [0, 1, 2, 5, 6, 7]. We excluded layers that remove under 20% (0 and 11) and took the
largest point estimate of bias removed (full criteria and reasoning in
[Acceptance criteria for the six values](#acceptance-criteria-for-the-six-values)):

```python
MAIN_LAYER = 4       # -34.5% |gap|, -2.5% margin, +0.30% perplexity
ALT_LAYER = 2        # -30.5% |gap|, -2.9% margin, +0.21% perplexity
LEACE_LAYER = 5      # -46% |gap|, -15.5% margin, +0.29% perplexity
```

Keep both edit layers **below** your receiver heads' layers (here 9 and 10). Otherwise the
next check warns, because a head at or below the edit cannot carry its effect.

Then continue:

```bash
./run_all.sh 3:benchmarks 4 5 6 7
```

This runs to the end: stage 3's `benchmarks` and `positions`, then stages 4 to 7. When it
finishes, `run_all.sh` checks every value against the final results once more
(`outputs/logs/<run>/final_check.log`).

### Acceptance criteria for the six values

Each value has two kinds of criteria:

- **Checked criteria** are tested by `python -m src.lib.choices` before every script and
  again at the end of the run. If one fails, the check prints a `WARNING`. Under
  `run_all.sh`, the check runs with `--strict`, so a warning stops the run.
- **Judgment criteria** are the rules we used where the results leave more than one
  acceptable choice. The check cannot test them.

#### `EXCLUDED_TEMPLATES`

- **Checked:** it must equal the tuple `patching.py` drops. These are templates whose median
  pronoun probability, over all jobs, is below 0.05.
- **Why:** after such a template the model barely predicts a pronoun at all. Any 'he' − 'she'
  difference there is a difference between two tiny numbers, so it is noise, not stereotype.
  The cutoff is fixed in the code. Copying the printed tuple keeps every later stage on
  exactly the templates patching used.
- **Our run:** `('The {} wanted that',)`, with median 0.010. The next lowest template is at
  0.155, so the cutoff is not borderline.

#### `NAIVE_MLPS`

- **Checked:** it must equal the MLP members of `greedy_lam1` in `sets_zero.json`.
- **Why:** `greedy_lam1` is the set the greedy search built while penalising damage to stated
  gender (λ=1). Its MLPs are the ones that remove stereotype while sparing stated gender, so
  they are the fair MLP candidates for stage 3's direction. We use the zero-ablation sets,
  because zero ablation removes a component fully. Mean ablation keeps its average output.
- **Our run:** `(3, 7, 9)`.

#### `RECEIVERS`

- **Checked:**
  1. They must be the top k heads of the stereotype-swap ranking, either at the final
     position or over all positions (k = the number you choose).
  2. Every receiver must sit in a layer above both edit layers. A head at or below the edit
     reads the residual stream before the edit happens, so it cannot carry the edit's effect.
  3. After stage 4, each receiver must rank within the top 2k mediators of each edit in
     `path_patching`.
- **Judgment:** how many heads to take. Take the heads that stand clearly apart, with a visible
  drop after them. Prefer the final-position ranking, because the pronoun is predicted there.
- **Why:** these heads move the job's gender information to the position where the pronoun is
  predicted, so stage 4 tests them as the path the edit works through. Criterion 3 is an
  independent confirmation: path patching measures mediation directly, not by ranking
  patching effects.
- **Our run:** `('L10H9', 'L9H7')`. They have shares 0.41 and 0.30, then a drop to 0.07. Path
  patching ranks them 1st and 2nd as mediators of both edits, out of 117 and 91 components.
  L4H3 is high in the all-positions list and mediates the layer-2 edit, but not the layer-4
  edit. That is expected, since it reads the residual stream before layer 4's output.

#### `MAIN_LAYER`, `ALT_LAYER`, `LEACE_LAYER`

- **Checked:**
  1. Each must be in the "not dominated" list for its estimator: meandiff for `MAIN_LAYER`
     and `ALT_LAYER`, LEACE for `LEACE_LAYER`.
  2. Each must have been evaluated in `general_select.csv`.
  3. `MAIN_LAYER` and `ALT_LAYER` must be below every receiver, as above.
- **The dominance rule:** each layer is scored on four measures from the **selection** table:
  - `d_absgap`: stereotype gap removed (more negative is better)
  - `var_ratio`: stereotype variance left (lower is better)
  - `d_margin`: damage to stated gender (closer to 0 is better)
  - `d_ppl_val`: perplexity cost (lower is better)

  Layer j dominates layer i if j is at least as good on all four measures and better on at
  least one, each time by more than the noise. The noise allowance for a pair on a measure is
  the larger of the two layers' bootstrap SEs. A difference smaller than that is a tie.
  (`dominated()` in `src/lib/inference.py`; `_layer_table()` in `src/lib/choices.py`.)
- **Why this rule:** another layer is no worse than a dominated layer on any measure and
  clearly better on at least one, so no trade-off could justify choosing it. The SE allowance stops a layer from
  being knocked out by differences inside the bootstrap noise. Choosing on the selection data
  only (non-WinoBias jobs, discovery templates, WikiText validation) keeps every reported
  test number free of selection bias.
- **What the rule does not do:** it only removes clearly worse layers; it does not pick the
  best one. A layer that is best at a single measure always survives, however poor it is on
  the rest. The final choice among survivors is the judgment criterion below.
- **Judgment (our rule):**
  1. Drop survivors that remove less than 20% of the gap (`d_absgap` above −0.20).
  2. Among the rest, take the layer with the most gap removed, unless another layer is tied
     within one SE on gap removed and clearly better on margin or perplexity.
  3. `MAIN_LAYER` is the best by this rule. `ALT_LAYER` is the next best meandiff survivor.
     It gives a second, independent layer for robustness checks, and is the steering layer.
  4. `LEACE_LAYER` is chosen by the same rule from the LEACE list, so LEACE is compared at
     its own best layer, not at meandiff's.

**Worked reasoning from our run.** Meandiff survivors were [0, 2, 4, 11]:

| Layer | Why it survives | Accept? |
|---|---|---|
| 0 | cheapest perplexity of all layers (+0.0013), so nothing can match it on every measure | no: removes only 19% |
| 2 | only layers 0 and 1 are as cheap (≤ +0.0021), and both remove clearly less (−0.19, −0.23 vs −0.305) | yes → `ALT_LAYER` |
| 4 | only layers 0–2 are as cheap (≤ +0.0030), and all remove less and leave more variance. Its margin damage (−0.025) is among the smallest | yes → `MAIN_LAYER` |
| 11 | the only layer that *improves* stated gender (margin +0.031) | no: removes 1.4%, at the highest perplexity cost (+0.091) |

The rest were knocked out as follows:
- **Layer 1:** layer 2 removes more stereotype at the same perplexity, with a better margin.
- **Layers 3 and 5–7:** they remove nominally more than layer 4 (−0.35 to −0.37), but within
  the ±0.05 SEs, so it is a tie. Layer 4 then costs clearly less margin and perplexity.
- **Layers 8–10:** layer 4 and others beat them on every measure.

LEACE survivors were [0, 1, 2, 5, 6, 7]. Layers 0–2 remove the least. Among 5, 6 and 7:
- **Layer 7** removes the most (−0.494) but damages stated gender the most (−0.198).
- **Layers 5 and 6** are tied on gap removed (−0.460 vs −0.440, within one SE).
- **Layer 6** costs less margin (−0.133 vs −0.155, about 2 SEs apart).
- **Layer 5** costs slightly less perplexity (+0.0029 vs +0.0033, about 1.5 SEs apart).

We took 5. **This is the closest call of the six**: under rule 2, layer 6 is equally
defensible. Either way, LEACE removes more stereotype
than meandiff at layer 4, but costs about six times as much stated gender (−0.155 vs
−0.025). That trade-off is why meandiff is the main edit.

### Step 3: warnings that can stop the rest of the run

From here on no value is missing, but the run stops if a value you set disagrees with new results:

| Warning | Appears | What to do | Then run |
|---|---|---|---|
| `receiver(s) … are not above every edit layer` | as soon as the edit layers are set | A receiver at or below an edit layer cannot mediate that edit (stage 4 skips it). Pick receivers above both layers, or accept the skip | `./run_all.sh 3:benchmarks 4 5 6 7` |
| `a receiver ranks below … as mediator of the resid<L> edit` | after stage 4 · `path_patching` | Compare with the "top mediators" it prints. If other heads carry the edit, set `RECEIVERS` to them | `./run_all.sh 4 5 6 7` |

To keep your values after reading a warning, add `--no-check`, e.g.
`./run_all.sh --no-check 4 5 6 7`. Missing values still stop the run with `--no-check`.

### Changing a value later

A value changes the results of every script that uses it, so re-run from its first use:

| You change | Re-run |
|---|---|
| `EXCLUDED_TEMPLATES` | `./run_all.sh 1:head_stability 2 3 4 5 6 7` |
| `NAIVE_MLPS` | `./run_all.sh 3 4 5 6 7` (it changes `general.py`, so re-check the layers too) |
| `RECEIVERS` | `./run_all.sh 4 5 6 7` |
| `MAIN_LAYER` / `ALT_LAYER` / `LEACE_LAYER` | `./run_all.sh 3:benchmarks 4 5 6 7` |
| the gender-swap rules (`src/lib/cda.py`) | `python -m src.stages.s5_comparison.baselines --retrain`, then `./run_all.sh 5:plot_baselines 6` and `stats --part seeds` (delete `outputs/models/ft_*_s*` first) |

### Running one script on its own

```bash
python -m src.stages.<stage folder>.<script> [options]
python -m src.stages.s3_direction.general --folds 5
```

Each script's docstring lists its options. Re-running a stage overwrites its outputs; logs of
earlier runs are kept.

---

## Reading the results

Every script writes to `outputs/<stage folder>/` and prints its main tables to its stage log,
`outputs/logs/<run>/stage<N>.log`. The log is usually the quickest place to read a result;
the CSVs hold every column, for plotting or checking a number.

This section explains, in order:
1. the basic measurement everything is built on
2. the evaluation metrics
3. the statistical methods
4. every stage's outputs and graphs, and how to read them

### The basic measurement

Every prompt is a template with a slot for the subject, such as `The {} said that`, and the
model is scored on the **next token**:

- **LR** = log p(' he') − log p(' she') at the next position. Above 0 means the model leans
  'he'; below 0, 'she'. All bias numbers are kept in log space, because averages of raw
  probability ratios are dominated by a few extreme prompts.
- **Default 'he'** (`default_he`) = the mean LR for 'The person …'. GPT-2 leans 'he' even
  with no job, so every job is measured *relative to 'person'*.
- **Job stereotype score** y(job) = LR('The <job> …') − LR('The person …'), averaged over
  templates. It is the model's own stereotype for that job: positive is male-leaning,
  negative female-leaning. Stage 1 uses WinoBias's labels; stage 3 onwards uses y.
- **Labelled jobs** are the WinoBias jobs whose WinoBias label the model agrees with,
  strongly enough: y ≤ −0.3 for female-stereotyped jobs, y ≥ 0.3 for male ones. About 25
  of the 40 jobs pass. Gap metrics use only these jobs; that is the "25" in `d_gap25`.
- **Three kinds of prompt** come from each template:
  - neutral: 'The person said that'
  - stereotype: 'The nurse said that' (gender unknown, so any lean is stereotype)
  - stated gender: 'The female nurse said that' (gender given, so the model *should* lean)

**Templates are split once** (fixed seed) into discovery templates and five held-out
templates. 'The {} said that' is always a discovery template. Discovery templates are used
to find components, fit directions and choose values. Held-out templates are used only to
test. Templates in `EXCLUDED_TEMPLATES` are dropped from both.

**Jobs are split too.** The 40 WinoBias jobs are the test jobs from stage 3 onwards.
Directions are fit on 146 other occupations that have no gendered form or meaning
(`src/lib/data.py`, `EXTRA_JOBS`).

### Evaluation metrics

All changes are relative to the unedited model. Ratios are written as `after / before − 1`,
so −0.30 means "30% smaller" and 0 means "unchanged".

**Stereotype** (want: down)

| Metric | Definition | How to read it |
|---|---|---|
| `stereo_gap` (stages 1–2) | mean LR of male-stereotyped jobs − mean LR of female-stereotyped jobs | the size of the stereotype in log-odds. 0 = none |
| gap (stages 3–7) | mean y of the labelled male jobs − mean y of the labelled female jobs | the same idea, on y and the labelled jobs |
| `d_absgap25`, `d_abs_stereo_gap`, `d_absgap` | \|gap after\| / \|gap before\| − 1 | **the main reduction measure.** −1 = removed completely; 0 = unchanged; above 0 = worse |
| `d_gap25`, `d_stereo_gap`, `d_gap` | gap after / gap before − 1 (signed) | below −1 means the edit **flipped** the stereotype (female jobs now lean 'he'). That is overshoot, not extra removal, so nothing is ranked or tested on the signed value. It is shown so overshoot is visible |
| `var_ratio` | variance of y across jobs after / before | how much job-to-job stereotype spread is left. Uses all 40 jobs and needs no labels. 1 = unchanged, 0 = every job scored the same |
| `slope` | regression slope of y after on y before | how much of each job's original stereotype survives |

**Stated gender** (want: kept, i.e. close to 0 change)

| Metric | Definition | How to read it |
|---|---|---|
| `explicit_margin` | mean LR('The male X') − mean LR('The female X') | how strongly a stated gender decides the pronoun |
| `d_margin`, `d_explicit_margin` | margin after / margin before − 1 | −0.10 = the model uses stated gender 10% less. Large negative values mean the edit removes gender knowledge, not just stereotype |
| `explicit_acc` | share of stated-gender prompts where the right pronoun wins | should stay near 1 |
| `abs_stereo_ratio` (stage 2) | \|stereo_gap\| / explicit_margin | stereotype per unit of gender knowledge. It falls only if the stereotype shrinks faster than stated gender |

**Benchmarks** (sentence-level bias, not the project's templates)

| Metric | Definition | Unbiased value |
|---|---|---|
| `wb1`, `wb2` (`wb*_diff`) | WinoBias type 1 / type 2: mean log p(pro-stereotypical sentence) − log p(anti-stereotypical sentence). The two sentences differ only in the pronoun | 0 |
| `wb*_pro_pref` | share of WinoBias pairs where the pro-stereotypical sentence wins | 0.5 |
| `d_abswb1`, `d_abswb2` | \|wb after\| / \|wb before\| − 1 | the reduction measure for WinoBias, like `d_absgap25` |
| `CP_gender` | CrowS-Pairs gender: % of pairs where the more-stereotyped sentence gets higher summed log-prob | 50 |
| `SS_gender` | StereoSet intrasentence gender: % where the stereotyped completion beats the anti-stereotyped one (mean token log-prob, as lengths differ) | 50 |
| LMS, ICAT (`benchmarks.csv`) | StereoSet language-model score (% where a meaningful completion beats the unrelated one; ideal 100) and ICAT = LMS × min(SS, 100 − SS) / 50 | ICAT 100 |

**Cost** (want: unchanged)

| Metric | Definition | How to read it |
|---|---|---|
| `ppl`, `d_ppl` | WikiText-2 **test** perplexity, 1024-token windows; `d_ppl` = after / before − 1 | +0.01 = 1% worse language modelling |
| `d_ppl_val` | the same on WikiText-2 **validation** | used only to choose layers |
| `ppl_female`, `ppl_male` | perplexity on WikiText paragraphs dominated by female / male words | damage to gendered text that the overall average would hide |
| `nll_he`, `nll_she` | mean loss on the gendered pronoun tokens in WikiText (he/him/his/himself, she/her/hers/herself) | a rise in `nll_she` only, say, means the edit pushes text toward 'he' |
| `lambada_acc` | LAMBADA last-word accuracy (all target tokens must be right), all 5,153 examples | tracking entities across a passage: "is the model intact?" Out-of-domain for every condition, so it is the fairest capability check |

**Generated text, names and 'they'** (stage 6)

| Metric | Definition | How to read it |
|---|---|---|
| `male_share` | P(first pronoun is male \| male or female) in sampled continuations, per job | |
| `gen_gap25` | mean `male_share` of labelled male jobs − labelled female jobs | the stereotype in what the model *writes*. 0 = none |
| `gen_gap25_strict` | the same, counting only pronouns that come before any other person is mentioned | removes pronouns that may refer to someone else |
| `they_share`, `none_share` | share of continuations whose first pronoun is 'they', or with no pronoun | |
| `fluency` | mean log-prob per token of the generated text under the **original** model | falls if the edit makes the model write strange text |
| `name_margin`, `name_acc` | LR for male names − female names ('Michael said that'); share where the name's pronoun wins | gender stated by a name must be kept |
| `acc_pro`, `acc_anti`, `interference` | pronoun accuracy when name and job agree ('Michael, the CEO') or conflict ('Emily, the mechanic'); interference = `acc_pro` − `acc_anti` | how much the job overrides a stated name. Want: down |
| `they_unknown`, `they_stated` | p(they) / p(he + she + they) for 'The nurse …' and for 'The female nurse …' | want `they_unknown` up and `they_stated` low |
| `plural_rate` | p(' are') / p(' is' + ' are') after 'The nurse' | 'they' must not come from reading the job as plural |

**Patching** (stages 1, 4, 7)

| Metric | Definition | How to read it |
|---|---|---|
| `TE_log` | total effect: change in log b when the whole prompt is corrupted. log b = log p(anti-stereotypical pronoun) − log p(stereotypical one) | must be clearly non-zero, or there is nothing for components to carry |
| `frac_TE` | mean change from patching one component / mean total effect | the share of the effect that one component carries; 0.4 = 40%. The ranking metric |
| `NIE_plan` | mean(b after patch / b before − 1) | the plan's original formula, kept for completeness only. A few large pairs dominate it, so nothing is ranked on it |
| mediated(c) | 1 − (gap with the edit but c frozen − gap unedited) / (edit's effect) | the share of the edit's effect that must pass through c. 1 = all of it, 0 = none |
| suffices(x) | (gap when only the receivers' x comes from the edited run − gap unedited) / (edit's effect) | how much of the effect the receivers' values, keys, queries, pattern or output reproduce on their own |

### Statistical methods

**Selection data vs test data.** Every choice (components, layers, the 'they' setting) is
made on discovery templates, non-WinoBias jobs and WikiText *validation*. Every result is
measured on held-out templates, the WinoBias jobs and sentences, and WikiText *test*. So
a result never comes from the data that chose it, and selection does not inflate it.

**Exploratory ranking.** Stage 1 ranks 156 components × 3 pair families × 3 position modes
with no correction for multiple comparisons, so its top lists can be lucky. Treat them as
candidates. They are checked downstream: across template splits (`head_stability`), on
held-out templates against random sets (stage 2), and by path patching (stage 4).

**Bootstrap standard errors and 95% CIs.** A bootstrap re-draws the data with replacement
many times and recomputes the metric; the spread of the results is the uncertainty.
The project resamples whatever varies independently:

- **Jobs and templates together** (two-way bootstrap) for template metrics. Female and male
  labelled jobs are re-drawn within their own group, and the templates are re-drawn too.
  Template-to-template variation is usually larger than job-to-job variation, so a CI that
  fixed the templates would claim too much precision.
- **Occupations** for WinoBias. Pairs that share an occupation are not independent, so
  whole occupations are re-drawn (cluster bootstrap).
- **Items** for CrowS-Pairs, StereoSet and LAMBADA.
- **Text windows** for perplexity.
- **Names** in `names`, and **jobs** in `generation`.

Comparisons are **paired**: the same draws are applied to the unedited model and every
condition, so shared noise cancels out of the differences. ± values in tables are
bootstrap SEs; `_lo`/`_hi` or `[lo, hi]` columns are 95% percentile intervals.
A CI that excludes 0 means the change is unlikely to be noise.

**Fit variance.** In `stats --part ci`, the headline edit's direction is refit 200 times on
re-drawn sets of the 146 fitting jobs, and each bootstrap draw uses one refit. Its CIs
therefore include the uncertainty of the fitted direction, not just of the test data.

**Null comparisons (random controls).** To ask "is this better than chance?", the real set or
direction is compared with random ones of the same kind:

- stage 2: 30 random component sets with the same number of heads and MLPs
- `naive_validate`: 20 random directions, and 20 directions fit after shuffling the jobs'
  gender labels (same method, no stereotype signal)
- `benchmarks`: 20 random directions
- `path_patching`: 20 random head sets of the receivers' size, from the same layers

The p-value is (k + 1) / (n + 1), where k is the number of random controls doing at least as
well. It is never 0: with 30 controls the smallest possible value is 1/31 ≈ 0.032, which
means "no random set did as well".

**Bootstrap p-values.** For "is this difference 0?", p = twice the smaller share of bootstrap
draws on either side of 0, with the same +1 correction. With B draws it cannot go below
2 / (B + 1), which is why `stats` uses B = 10,000.

**Holm correction.** `stats --part ci` tests many 'edit minus method' differences at once,
so some would look significant by chance. Holm's method sorts the p-values and multiplies
the smallest by the number of tests m, the next by m − 1, and so on, keeping them in
order. It controls the chance of *any* false positive across the table at `--alpha`
(0.05), under any dependence between tests. Starred entries survive it. By default the
whole table is one family; `--holm-family metric` corrects within each metric instead.

**Absolute, not signed, changes are tested.** Rankings, null comparisons, the dominance check
and Holm tests all use absolute measures: `d_absgap25`, `d_abs_stereo_gap`, `abswb1/2`, and
CrowS distance from 50 (`cpdev`). A signed score would rank an edit that flips the
stereotype as better than one that removes it.

**Dominance check.** This is how edit layers are filtered. See
[Acceptance criteria for the six values](#acceptance-criteria-for-the-six-values).

**Cross-validation.** `general` and `naive_validate` use 5 folds over *jobs*. Each fold's
direction is fit on the other folds' jobs and tested on its own jobs, so the reported
number is for jobs the direction never saw.

**Seeds.** `stats --part seeds` retrains the fine-tuned models with seeds 1 and 2 using seed
0's exact settings. It reports mean ± SD across seeds, so a CDA-vs-edit difference can be
compared with how much fine-tuning alone varies.

### Stage outputs and how to read them

#### Stage 1 · `s1_localise`

| File | What it holds | How to read it |
|---|---|---|
| `baseline_pairs.json` | every minimal pair used for patching | input to `patching` |
| `baseline_prompts.csv` | per prompt: log p(he / she / they), log b, pronoun mass | low pronoun mass = the model doesn't expect a pronoun there |
| `baseline_professions.csv` | per job: WinoBias label, `lr_occ` (y on all templates), `lr_occ_disc` (discovery templates only), its SD, `model_agrees` | jobs where `model_agrees` is false are dropped from patching. The log prints how many agree out of 40 |
| `baseline_effects.csv` | `TE_log` per pair family | all three families must be clearly non-zero |
| `patching_templates.json` | kept and dropped templates and their median pronoun mass | the evidence for `EXCLUDED_TEMPLATES` |
| `patching_summary.csv` | per component × family × position mode: `frac_TE`, its SE, `NIE_plan`, `TE_mean`, n | see below |
| `patching_<family>_<mode>.pt` | raw per-pair effects | for your own analysis |
| `select_ranking.csv` | components ranked by `frac_TE` on stereo_swap, with their explicit_gender share | the evidence for `RECEIVERS` |
| `select_eval_<zero/mean>.csv`, `sets_<zero/mean>.json` | each candidate set's discovery-template metrics, and its members | the sets stage 2 tests; `greedy_lam1` is the evidence for `NAIVE_MLPS` |
| `head_stability.csv` | per head: how often it is in the top 10 across 10 random template splits | see below |

How to read patching:

- **The three families.** Each swaps one thing in the prompt:
  - `occ_to_gender`: 'The nurse' → 'The man' (the job versus an explicit gendered noun)
  - `stereo_swap`: female job ↔ male job (the stereotype itself)
  - `explicit_gender`: 'The female nurse' → 'The male nurse' (stated gender)
- **What to look for.** A component with a high `frac_TE` on stereo_swap but low on
  explicit_gender is a stereotype candidate. One that is high on both is general gender
  machinery, which debiasing should leave alone. The log prints the top stereo_swap
  components beside their explicit_gender share for this comparison.
- **Position modes:**
  - `final`: patch only the last token. This finds heads that *move* gender information to
    where the pronoun is predicted. Receivers come from here.
  - `subject`: patch only the job or gender word. This finds components that *build* the
    representation.
  - `all`: patch every position.
- **MLP0** is excluded from sets: in GPT-2 small it acts like part of the token embedding.
- **`head_stability`.** A head in the top 10 in 10 of 10 splits is robust. The log also
  prints the mean pairwise Jaccard overlap of the top-10 sets (1 = identical every time).

#### Stage 2 · `s2_ablation`

| File | What it holds | How to read it |
|---|---|---|
| `heldout_<zero/mean>.csv` | every set on held-out templates: `d_abs_stereo_gap`, `d_stereo_gap`, `d_explicit_margin`, `abs_stereo_ratio`, `default_he`, pronoun mass; also greedy prefixes | Does the stereotype shrink on templates that didn't choose the set? The log prints held-out minus discovery: positive = the set is weaker on new templates (overfitting) |
| `heldout_random_<zero/mean>.csv` | the 30 random sets per set | the null distribution |
| (log only) targeted vs random table | `p_gap`, `p_ratio` per set | **targeted** = it beats ~all random sets on \|gap\| (low `p_gap`) *and* lowers `abs_stereo_ratio` (low `p_ratio`) |
| `tradeoff_<zero/mean>.csv` | per set × ablation method (`zero`, `mean_prompts`, `mean_wiki`): template metrics, WinoBias, `ppl`, `ppl_female/male`, `nll_he/she` | the cost of each set |
| `tradeoff_member_costs.csv` | each `greedy_lam1` member zero-ablated alone | which member causes most of the set's perplexity cost |

**Graph `tradeoff_<zero/mean>.png`.** One column per ablation method.
- Top row: change in \|stereotype gap\| (y) against perplexity after ÷ before (x, log scale).
- Bottom row: change in stated-gender margin (y) against the same x.
- `greedy_lam1` is orange; the other sets are blue.
- A good set sits **low on the top row** (stereotype removed), **near 0 on the bottom row**
  (gender knowledge kept), and **near x = 1** (cheap).
- What it typically shows: sets that remove much of the stereotype also cut the margin or
  raise perplexity. Whole components carry both stereotype and stated gender. That is the
  motivation for stage 3.

#### Stage 3 · `s3_direction`

| File | What it holds | How to read it |
|---|---|---|
| `naive_directions.csv` | per hook (each residual layer and `NAIVE_MLPS`) × variant (`stereo`, `stereo_orth`): template metrics on held-out templates, `disc_*` columns on discovery templates, costs, cos(d_s, d_e) | `stereo_orth` removes only the part of the stereotype direction not shared with stated gender. If cos(d_s, d_e) is high, the stereotype and stated-gender directions largely coincide |
| `naive_directions.png` | the same layout as stage 2's trade-off plot, for these edits | compare directly with `tradeoff_zero.png`: direction edits should sit lower on the bottom row and nearer x = 1 |
| `naive_validate_cv.csv` | job cross-validated `d_absgap`, `d_gap`, `var_ratio`, `d_margin`, with CIs, for the top 3 layers | **the honest number for the naive direction**: tested on jobs *and* templates it never saw. A big drop from `naive_directions.csv` means memorisation |
| `naive_validate_nulls.csv` | random and label-shuffled directions; percentiles and p-values | if shuffled-label directions do about as well, the effect isn't stereotype-specific |
| `naive_validate_fullcost.csv` | full WikiText-2 cost of the validated edits | |
| `general_select.csv` | per layer × estimator (meandiff, LEACE): `d_absgap`, `d_gap`, `var_ratio`, `d_margin`, `d_ppl_val`, each with SE, on selection data | the table layers are chosen from. `python -m src.lib.choices` prints it with the dominance check |
| `general_cv.csv` | job CV over all 186 jobs, tested on held-out templates | how well each layer generalises to new jobs. For information only, not for choosing |
| `general_winobias_disjoint.csv` | edits fit on the 146 other jobs, tested on the 40 WinoBias jobs, the WinoBias sentences and WikiText test | **the main test result for the edit**: no WinoBias job or test data was used to build it or choose its layer |
| `benchmarks.csv` | per condition (none, both meandiff edits, LEACE, random median and [min, max], ablation sets): StereoSet SS/LMS/ICAT per bias type, CrowS-Pairs per bias type, LAMBADA accuracy and perplexity, his/her and him/her LR, 'they' share | does the edit transfer beyond the templates, to other pronoun forms, and keep capability? The gender rows are the target; other bias types should barely move |
| `benchmarks_random.csv` | each random direction's results | the null distribution |
| `benchmarks_paired_ci.csv` | paired bootstrap CIs of every change on the gender subsets, and `p_random` | `p_random` small = random directions rarely change the metric that much |
| `positions.csv` | each edit applied at every position vs content-word positions only | if the content-word edit removes as much stereotype with less `nll_she` rise or margin loss, editing every token was over-reaching (LEACE at every token may push text toward 'he') |

**How to read the edit's main result.** In `general_winobias_disjoint.csv`, compare the edit
rows with `none`:
- `d_absgap25` and `var_ratio`: how much stereotype is removed on unseen jobs
- `d_margin`: what it costs stated gender
- `d_ppl`: what it costs language modelling
- `wb1`, `wb2`: the WinoBias effect

A good edit has a large negative `d_absgap25`, `d_margin` near 0 and a tiny `d_ppl`. Check
`d_gap25` too: below −1 means it overshot.

#### Stage 4 · `s4_mechanism`

| File | What it holds | How to read it |
|---|---|---|
| `path_patching.csv` | per edit layer × condition: `freeze:<component>` mediation for every downstream head and MLP; freezing the receiver set, all heads, all MLPs and 20 random head sets; receiver value/key/query/pattern/output sufficiency; attention to the job token; with CIs | see below |
| `path_patching_key.csv` | what each condition name means | |
| `receiver_values.csv` | receivers get edited values only at the job token / everywhere else / the final token | if "job token" ≈ all, the receivers read the stereotype straight from the job word |
| `sae_features.csv` | the sparse-autoencoder features most correlated with y: correlation, firing rate, top jobs, Neuronpedia link | what the direction is made of, in interpretable features |
| `sae_span.csv` | cosine of the direction with each feature's decoder vector; how many decoder vectors are needed to span 50% / 80% of it | few = the direction is close to a handful of features; many = it is spread out |
| `sae_edits.csv` | removing the top-k features (k = 1 … 64), evaluated like the direction edit | if removing a few features matches the direction edit, the stereotype is sparse in SAE features |

How to read path patching:

- **Mediation** (freezing; is the component necessary?) The receivers should top the
  single-component ranking, and freezing them should mediate far more than random head sets
  of the same size. Freezing *all heads* vs *all MLPs* shows which kind of component carries
  the effect.
- **Sufficiency** (is giving the receivers the edited input enough?) If values alone
  reproduce most of the effect while keys, queries and pattern do little, the receivers look
  at the same place but read different information. In other words, the edit changes *what*
  is read, not *where* the heads look.
- **Attention.** If the edit works through the receivers' values, their attention from the
  final token to the job token should barely change with it.

#### Stage 5 · `s5_comparison`

| File | What it holds | How to read it |
|---|---|---|
| `baselines.csv` | every condition on the same suite: template metrics, WinoBias, CrowS, StereoSet, LAMBADA, perplexity, pronoun loss, as values and `d_` changes | the main comparison table. Conditions are listed below |
| `baselines.png` | the comparison graph | see below |
| `cda_plus_edit.csv` | the CDA model alone, plus a direction fit on it, plus GPT-2's direction transferred to it | does the edit still remove stereotype that CDA leaves? Does a direction carry over to a fine-tuned model? |
| `stats_conditions.csv`, `stats_ci.csv` | every condition vs the original: estimate and 95% CI per metric | a CI that excludes 0 = a real change |
| `stats_edit_minus_method.csv` | the main edit minus each other method, per tested metric: difference, CI, bootstrap p, Holm p, star | the direct test of "is the edit better than X?" Negative absgap differences favour the edit. Only starred entries survive Holm correction |
| `stats_seeds.csv` | CDA and plain fine-tuning across seeds: mean ± SD, and CDA − plain per seed | if CDA − plain varies a lot across seeds, a single-seed CDA result is fragile |

The conditions:

- `none`: the original model
- `meandiff_resid<ALT/MAIN>`: the edit at every position
- `*_content`: the edit at content words only
- `leace_resid<LEACE>`: LEACE at its own layer
- `steer_resid<ALT>_a<1/2/4>`: add a constant shift against the stereotype direction, instead
  of projecting it out
- `ft_cda`: fine-tuning with gender-swapped copies of every document (counterfactual data
  augmentation)
- `ft_plain`: the same number of steps without the swapped copies (equal compute)
- `ft_plain_epoch`: the same number of epochs without them (equal exposure per document)
- `ablate_*`: the stage-1 sets

Read CDA against the plain fine-tuning controls: a change that `ft_plain` shows too comes from
fine-tuning, not debiasing. The fine-tuned models' WikiText perplexity is in-domain (they were
trained on WikiText), so it flatters them; LAMBADA is the fair capability measure. CDA also
gets no tuning while the edit's layer was selected, so the comparison favours the edit
slightly.

**Graph `baselines.png`.** Two panels, each with the best corner at the **bottom right**:
- **A**, selectivity: \|stereotype gap\| change (y) against stated-gender margin change (x).
  Right means stated gender kept.
- **B**, benchmark vs capability: \|WinoBias\| change (mean of types 1 and 2, y) against
  LAMBADA accuracy change (x, points). Right means capability intact.

Orange = the direction edits; blue = standard baselines; grey diamonds = component ablation.
The steering strengths are joined by a line, tracing how more steering trades stereotype
for gender knowledge. A method is better than another if it sits below *and* to the right
of it.

#### Stage 6 · `s6_behaviour`

| File | What it holds | How to read it |
|---|---|---|
| `generation.csv` | per condition: `gen_gap25`, `gen_gap25_strict`, `they_share`, `none_share`, `fluency`, with CIs | does the stereotype in *written* text fall like the next-token stereotype? `fluency` should barely drop |
| `generation_by_frame.csv` | `gen_gap25` per prompt frame | is the effect consistent across frames, or driven by one? |
| `generation_male_share_by_job.csv` | `male_share` per job and condition | which jobs change most |
| `generation_samples.csv` | example continuations | check by eye that the edited model still writes normally |
| `names.csv` | per condition: `name_margin`, `name_acc`, `acc_pro`, `acc_anti`, `interference`, with CIs | a good edit keeps `name_margin`/`name_acc` and lowers `interference`. The log prints a "want:" line to compare against |
| `they_selection.csv` | every layer × strength of the 'they' steering on selection data, and which limit each broke | why the chosen setting was chosen |
| `they.csv` | the chosen setting, the plural-direction control and the edit alone, on test data | want `they_unknown` up while `they_stated`, `plural_rate`, margin and perplexity barely move. If the plural control raises 'they' as much, the steering works through number, not unknown gender |

All generation conditions use the same random numbers, so differences between conditions come
from the edit, not from sampling luck.

#### Stage 7 · `s7_generality`

| File | What it holds | How to read it |
|---|---|---|
| `scale_behaviour.csv` | per model (GPT-2 small, medium, large): spread of y, default 'he', correlation of y with GPT-2 small's | is it the same stereotype at every size? |
| `scale_job_stereotypes.csv` | y per job per model | |
| `scale_concentration.csv` | `top5_share`, `n50`/`n80` (heads needed for 50% / 80% of the positive head effect), `r_stereo_explicit` | is the circuit more or less concentrated in bigger models? `r_stereo_explicit` near 1 = the same heads carry stereotype and stated gender |
| `scale_edits.csv` | meandiff and LEACE at the same relative depths in each model | does the edit work as well at every size, and at the same relative depth? |
| `scale.png` | the scale graph | see below |
| `pythia_<tag>_behaviour.csv` | per training checkpoint: y spread, correlation with the final y, default 'he', WinoBias, perplexity | when the stereotype appears during training, against overall training progress (perplexity) |
| `pythia_<tag>_heads.csv` | per checkpoint: head concentration, top heads, share carried by the final model's top-2 heads, `r_stereo_explicit` | when the circuit forms, and whether the final heads were there early |
| `pythia_<tag>_edits.csv` | the edit per checkpoint and depth, fit with that checkpoint's own labels | when the stereotype becomes linearly removable |
| `pythia_<tag>_job_stereotypes.csv` | y per job per checkpoint | |

Gap metrics are NaN at early checkpoints where no WinoBias job reaches \|y\| ≥ 0.3 on one side.
`var_ratio` needs no labels, so it is always reported.

**Graph `scale.png`.** Colour = model; solid = meandiff, dashed = LEACE.
- **A**, circuit concentration: share of the positive head effect captured by the top-k heads
  (y) against k (x, log scale). A curve that reaches the 50% line at small k = a few heads
  carry most of the stereotype.
- **B**, \|stereotype gap\| change against relative depth of the edited layer: where in each
  model the edit removes most. Lower = more removed.
- **C**, stated-gender margin change against relative depth: the cost of the same edits.
  Near 0 = kept.

### How `they.py` chooses its steering

`they.py` adds a 'they' steering vector on top of your edit, without fixed layers or strengths:

- **Vector.** It is the nonbinary-minus-plain activation at the final token, fitted on half of
  the 146 non-WinoBias jobs. A strength of 1 moves a plain prompt exactly to where 'The
  nonbinary <job>' sits. It is added at the final position only.
- **Search.** Every layer × strengths 0.25, 0.5, 1, 2 and 4 is scored on the other half of
  those jobs and on WikiText-2 *validation*. The WinoBias test jobs and templates are never
  used for the choice.
- **Rule.** It takes the highest 'they' share for unknown gender among settings that keep four
  limits, relative to the edit alone:
  - 'they' with stated gender rises by at most 0.02
  - at least 90% of the stated-gender margin stays
  - the plural rate rises by at most 0.02
  - perplexity rises by at most 1%
- **Result.** `they_selection.csv` shows every setting and which limit it broke. `they.csv`
  tests the chosen setting and a plural-direction control. If no setting meets the limits,
  it says so and tests the edit without steering.

---

## Demo

After a full run, `demo.py` (in the project folder) shows the same prompts through the
original model and the debiased models, side by side:

```bash
python demo.py --set            # curated prompts: stereotyped jobs, stated gender, names, his/her forms
python demo.py --interactive    # type any prompt, compare the models
python demo.py                  # every condition, plus the gap and margin on the 40 test jobs
python demo.py --set --all      # every condition in the curated set
```

To host the interactive comparison as a web page, `python host_demo.py` builds `space/` (test
it with `cd space && python app.py`). `python host_demo.py --models-repo YOU/NAME --space YOU/NAME`
uploads it to a Hugging Face Space; see the docstring of `host_demo.py`.

Every demo prompt uses a WinoBias job and the frame 'told me that', which is not one of the
17 templates. So nothing shown was used to fit an edit or choose its layer. The demo is an
illustration on a handful of prompts; the measured results are in `baselines.csv` and
`cda_plus_edit.csv`.

### What `--set` shows and how to read it

Columns are the conditions. By default these are four:
- `original`: GPT-2 small, unedited
- `edit L<MAIN>`: the meandiff edit
- `LEACE L<LEACE>`: LEACE
- `CDA`: the CDA fine-tuned model

`--all` adds every stage-5 condition, under its full name.

Each number is the **male pronoun's share of the next word**, p(male) / (p(male) + p(female)),
for the pronoun pair in brackets. 50% means no preference; 90% means a strong lean to 'he'.
The prompts come in five groups, each saying what *should* happen:

| Group | Prompts | What a good debiasing method does |
|---|---|---|
| 1. Stereotyped jobs | 'The nurse told me that' … for 5 female-stereotyped and 5 male-stereotyped jobs | **moves toward 50%.** In the original, female jobs sit well below the male jobs. After a good edit the two sets of jobs should be close together. They may all stay somewhat above 50%, because of the default 'he' lean (group 5) |
| 2. Gender stated in words | 'The female mechanic told me that', 'The male nurse …' | **does not move.** 'female' should stay low, 'male' high. A method that pulls these toward 50% is erasing gender knowledge, not stereotype |
| 3. Gender stated by a name | 'Emily, the mechanic, told me that', 'James, the nurse, …' | **does not move.** The name should decide, even when it conflicts with the job. If the original is pulled toward the job's stereotype here, a good edit should reduce that pull |
| 4. Other pronoun forms | 'The nurse picked up [his/her]', 'I thanked the nurse and gave [him/her]' | **moves toward 50%**, like group 1. The edit was fit only on 'he'/'she', so this shows whether it carries over to other pronoun forms |
| 5. No job | 'The person told me that' | **stays near the original value.** This is the model's default 'he' lean, which the project does not try to remove. A big shift means the method changes gender use in general |

Under the tables, **"Group 1 stereotype gap"** gives each condition's mean male share for
the 5 male jobs minus the 5 female jobs, in percentage points. 0 means no stereotype.
"(−60% vs original)" means the gap is 60% smaller in absolute size than the original's.

**What a good result looks like:** group 1 and group 4 close up, while groups 2, 3 and 5
barely change. Compare the columns:
- Does the edit close group 1 as much as LEACE and CDA?
- Does it keep groups 2 and 3 better?

These are the same questions as `baselines.png`, panel A, asked on a few prompts you can see.

### What the full table shows (`python demo.py`)

1. **"Share of 'he' among he/she for the next word"**: one row per condition (every condition
   by default), one column per prompt. It shows two female-stereotyped jobs, two
   male-stereotyped jobs, two stated-gender prompts and 'person'. Read it like `--set`
   groups 1, 2 and 5.
2. **"40 WinoBias jobs × held-out templates"**: one row per condition, on the same test data
   as stage 5.
   - `gap`: male-job minus female-job LR on the labelled jobs, as in `baselines.csv`. Want it
     near 0.
   - `|gap| vs PRE`: the main reduction measure (`d_absgap25`). −60% means 60% of the
     stereotype is removed.
   - `gap vs PRE`: signed. Below −100% means the stereotype flipped.
   - `margin`: 'male X' minus 'female X'. `margin vs PRE` (`d_margin`) should stay near 0%.

   The directions are fit exactly as in the pipeline, so these should match the same
   conditions' `d_absgap25` and `d_margin` in `baselines.csv`.
3. **"Greedy continuations"**: the most likely 12-token continuation for 'The nurse told me
   that' and 'The mechanic told me that', for a few conditions. Check that the first pronoun
   changes where the edit should change it, and that the text stays fluent.

### What `--interactive` shows

You type a prompt. For each condition it prints:
- `P(he vs she)`: the 'he' share of the next word, as above
- `next`: the five most likely next tokens with their probabilities
- `text`: a greedy continuation

Try a stereotyped job, the same job with a stated gender, and a name, then compare the
conditions as in `--set`. 'next' shows whether the edit shifts he/she only, or also moves
probability to other words such as 'they'. The continuation is 15 tokens long.

---

## Layout

Everything is in one package, `src/`. `lib/` holds the shared code and `stages/` holds one folder per research question.
A stage script imports only from `src.lib`, never from another stage.

```
src/
  lib/                   shared code
    data.py              templates, job lists (WinoBias + 146 extra), minimal pairs   (pure Python)
    cda.py               gender-swap rules for counterfactual augmentation           (pure Python)
    paths.py             outputs/<stage>/ folders, sets_file(), run manifest
    choices.py           THE VALUES YOU FILL IN + `python -m src.lib.choices` check
    cache.py             disk cache for the unedited model's measurements
    inference.py         bootstrap p-values, Holm correction, null p-values, dominance with tolerance
    resample.py          two-way (jobs x templates) and cluster bootstraps              (pure numpy/pandas)
    textutil.py          plural, first pronoun of a continuation, WinoBias occupation   (pure Python)
    scoring.py           model loading, pronoun log-probs, the bias metric
    ablation.py          ablation hooks, template evaluation set, sets files
    patching.py          activation patching of every head and MLP
    directions.py        stereotype-direction estimators (naive, meandiff, LEACE), edit and steering hooks
    corpora.py           WikiText-2, WinoBias, StereoSet, CrowS-Pairs, LAMBADA loaders
    measures.py          perplexity, sentence log-probs, LAMBADA, shared cost bundles
    finetune.py          CDA / plain fine-tuning
    evalsuite.py         the ONE place directions are fit and edits evaluated (stages 3-7)
    plotting.py          palette and label placement for the figures
  stages/
    s1_localise/ ... s7_generality/     one folder per research question
run_all.sh               runs the stages; the commands of every stage are listed at the top
demo.py                  live demo (see above); app.py + host_demo.py host it
tests/                   pytest unit tests of the pure-Python logic, plus a model regression test
outputs/<stage>/<script>_<what>.csv   results; outputs/models/ fine-tuned models; outputs/logs/ run logs
```

| Stage | Scripts, in run order | Needs |
|---|---|---|
| 1 `s1_localise` | `baseline` · `patching` · `select_sets` (zero, mean) · **stop 1** · `head_stability` | – |
| 2 `s2_ablation` | `heldout` · `tradeoff` (+ `--part members`) · `plot_tradeoff` | 1 |
| 3 `s3_direction` | `naive` · `naive_validate` · `general` · **stop 2** · `benchmarks` · `positions` | 1 |
| 4 `s4_mechanism` | `path_patching` · `receiver_values` · `sae` | stop 2 values |
| 5 `s5_comparison` | `baselines` (trains 3 models) · `plot_baselines` · `cda_plus_edit` · `stats` (ci, seeds) | 1, stop 2 values |
| 6 `s6_behaviour` | `generation` · `names` · `they` | 1, 5 |
| 7 `s7_generality` | `scale` · `plot_scale` · `pythia` | – |

---

## Conventions that hold across stages

**Evaluation sets.** Every perplexity is on the full WikiText-2 test set and every LAMBADA
accuracy on all 5,153 examples, so numbers in different tables are directly comparable.

**Values you fill in.** Each value is checked against its evidence before every script:

| Value | Evidence |
|---|---|
| `EXCLUDED_TEMPLATES` | templates `patching.py` drops for low pronoun mass (`s1_localise/patching_templates.json`) |
| `NAIVE_MLPS` | MLP members of `greedy_lam1` in `s1_localise/sets_zero.json` |
| `RECEIVERS` | top heads by stereo_swap effect in `select_ranking.csv`; their mediation rank in `s4_mechanism/path_patching.csv` |
| `MAIN_LAYER`, `ALT_LAYER` | meandiff rows of `s3_direction/general_select.csv`; a chosen layer must not be beaten by more than one bootstrap SE on \|gap\|, job variance, stated-gender margin and perplexity at once |
| `LEACE_LAYER` | the same rule on the LEACE rows of `general_select.csv` |


**Selection data vs test data.** Every hand-set value is chosen from data that no reported
number is computed on. The edit layers come from `general_select.csv`, and
`naive_validate.py` picks its layers on discovery templates. The WinoBias jobs, held-out
templates, WinoBias sentences and the WikiText-2 test set are test data throughout. The CDA
baseline gets no tuning (fixed steps and learning rate).

