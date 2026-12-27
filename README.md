# Predicting Which AI-Generated Voices Deceive Human Listeners from Audio and Transcripts across Unseen Speech Generators

**Authors:** Hoàng Đức Trung and Nguyễn Thanh Hào, University of Economics Ho Chi Minh City

## Research questions

This study asks whether audio features help predict when a listener will mistake an AI-generated voice for a real human voice.

We study three questions.

- **RQ1.** How much do audio features improve prediction for speech generators and generator families absent from training, and does a gain remain when predicted speech quality (MOS) and detector scores are available?
- **RQ2.** Does any improvement reflect differences between generators or between clips within a generator, and how much remains when clips share the same sentence?
- **RQ3.** Are generators that listeners judge as real more often also judged as real more often by an audio deepfake detector?

The code and its logs were written before the questions were renumbered. In the code, `RQ1b` is RQ2 of the paper and `RQ2` (task name `rq2`) is RQ3 of the paper. V2 is Test 1.

One observation is one listening trial. The target is 1 when a listener selects "real" for an AI-generated voice and 0 otherwise.

The term *deception* refers only to this response in a listening game. The study does not measure fraud or deception in real-world situations.

The main evaluation is a prespecified comparison using cross-validation on partially inspected data. It does not provide independent confirmation on a new dataset.

## Data

Both datasets are available from their original sources under CC BY-NC 4.0.

| Dataset | Source | Revision information |
|---|---|---|
| Human listening trials | [mueller91/human-perception-audio-deepfake-2026](https://huggingface.co/datasets/mueller91/human-perception-audio-deepfake-2026) | Revision `5b8c87d214b883ccd6df98e7516bcae6d5b2e539` |
| MLAAD English synthetic speech | [mueller91/MLAAD](https://huggingface.co/datasets/mueller91/MLAAD), `fake/en` | Revision `d7a7baa1300ad0170ad9b3dde7ea4f6f0cd1369f` for MOS and detector scoring; the Test 1 download used `main` (see below) |

The original dataset papers are available at [arXiv 2605.26136](https://arxiv.org/abs/2605.26136) and [arXiv 2401.09512](https://arxiv.org/abs/2401.09512).

Download both datasets directly from their original sources. MLAAD requires a Hugging Face account and acceptance of its access conditions. Follow the attribution and noncommercial use requirements of both datasets.

**This repository contains no audio files, transcripts or individual listening records.** It also excludes clip-level features, clip-level scores and trial-level predictions.

### Data versions

- `data.csv` SHA-256: `e814ebab83baf731c53e3f91a05edaa496cefab388ba760dcf8a7ac3104247de`.
- The Test 1 download used the `main` branch of MLAAD without recording a revision. The scoring logs of 26 December 2026 show that `main` still pointed to `d7a7baa1300ad0170ad9b3dde7ea4f6f0cd1369f`, and the Hugging Face API listed the last change as 8 December 2026. We infer that both downloads used the same revision.

### Data selection

The cleaned dataset excludes ASVspoof 5, `dev01` and synthetic InTheWild trials. We retain only the first trial for each listener and clip pair.

| Dataset | Trials | Clips | Generators | Listeners |
|---|---:|---:|---:|---:|
| Cleaned listening data | 19,305 | 15,479 | 100 | 1,758 |
| Test 1, V2 | 15,281 | 12,416 | 99 | 1,735 |
| Test 2, family split | 15,259 | 12,416 | 99 | 1,735 |

The positive rate was 29.1% in the cleaned listening data and 29.31% in Test 2.

The selected audio subset reflects the original download limit. OpenVoiceV2 had no matching audio directory in the MLAAD source used for V2.

V2 retained repeated listening trials. Test 2 uses the cleaned data within the same audio subset.

## Repository contents

| Path | Purpose |
|---|---|
| `code/vo2.py` | Test 1: download, WavLM and MiniLM features, models |
| `code/phan_tich.py` | Main analysis: Tests 2 and 3, ablation, robustness, RQ2, RQ3 (file unchanged since 26 December 2026, 20:10) |
| `code/trich_diem.py` | Predicted MOS, detector scores, transcript features, features of the reserved clips |
| `code/kiem_thu.py` | Tests of the main code on synthetic data |
| `code/kiem_doc_lap.py`, `code/kiem_doc_lap_phep3.py` | Second implementation of Tests 2 and 3, written by ChatGPT from a specification |
| `code/tinh_them.py` | Post hoc analyses P1 to P5 and P7 |
| `code/vo_p04.py` | Data audit |
| `code/rq3_before_after_repeats.py` | RQ3 correlation before and after repeated rounds were removed |
| `code/notebook_builders/` | Scripts that write the Kaggle notebooks, including the post hoc analyses P8 to P14 |
| `code/figures/` | Scripts for Figures 1 to 5 |
| `code/ve_hinh.py` | Plot helper used by the analysis notebooks |
| `vo_ho.csv` | Mapping of 100 generator names to 54 families, with a reason for each assignment (reasons in Vietnamese). This is the locked table; see the note on P14 below |
| `figures/` | Figures 1 to 5 of the paper |
| `results/` | Aggregate results as CSV files |
| `REPRODUCIBILITY_CHECKLIST.md` | Reproducibility status and supporting evidence |

Aggregate result files:

- `results/table_5_data_flow.csv`: Data flow
- `results/table_7_main_tests.csv`: Main tests
- `results/table_8_additional_metrics.csv`: Additional metrics, split by family
- `results/table_9_ablation.csv`: Ablation, model variants, and restricted samples, split by family
- `results/table_10_generator_level.csv`: Between-generator, within-generator, and sentence analyses
- `results/additional_tests.csv`: Reserved clips and other ways of averaging (Sections 4.3 and 4.5)

Post hoc analyses and the script for each:

| Code | Analysis | Script |
|---|---|---|
| P1 to P5, P7 | Difference between logistic and boosting gains, other split seeds, between and within parts, additional metrics | `code/tinh_them.py` |
| P8 | Listener history with each response counted once | `code/notebook_builders/dung_so_doi_chung.py` |
| P9 | Wider grid of C | `code/notebook_builders/dung_so_noi_luoi.py` |
| P10 | Shuffled labels | `code/notebook_builders/dung_so_xao_nhan.py` |
| P11 | WavLM against 12 simple acoustic features | `code/notebook_builders/dung_so_n7.py` |
| P12 | Automatic measurements of clips with large errors | `code/notebook_builders/dung_so_p12.py` |
| P13 | Base rate, equal family weights, leaving out one family | `code/notebook_builders/dung_so_p13.py` |
| P14 | Corrected family tables | `code/notebook_builders/dung_so_p14.py` |

The locked family table does not fully follow the same-company rule: it separates some generators from Microsoft and from OpenBMB. We kept it for the main results. With these families merged (P14, post hoc, 51 families), the gain was 0.061 [0.036, 0.092] in Test 2 and 0.059 [0.032, 0.081] in Test 3.

Comments in the code are mostly in Vietnamese.

## Evaluation method

The main models use L2-regularized logistic regression.

- **M2** uses previous listener responses, the number of previous trials, clip duration and transcript features.
- **M4** adds frozen WavLM-base audio features to M2.
- **N2** extends M2 with previous listener accuracy and the previous rate of accepting synthetic speech as real.
- **N4** adds frozen WavLM-base audio features to N2.
- **N5** adds predicted MOS and continuous detector scores to N2.
- **N6** adds frozen WavLM-base audio features to N5.

Audio features use the first eight seconds of each clip and are reduced to 128 dimensions. The main transcript representation uses MiniLM features reduced to 32 dimensions, together with text statistics.

Test 1 uses ten folds grouped by generator name. Test 2 uses ten folds grouped by generator family.

For Test 2, we remove training examples whose sentence identifiers also occur in the test fold. We recompute listener history for both training and test examples after excluding responses to the families being evaluated. The same restrictions apply to inner validation folds.

The main metric is the difference in pooled out-of-fold ROC AUC, written as ΔAUC. A higher AUC indicates better ranking of positive and negative trials.

The three tests follow a fixed order.

| Test | Comparison | Required ΔAUC | Additional requirement |
|---|---|---:|---|
| 1. Generator names | M4 − M2 | ≥ 0.03 | Lower 95% confidence limit above zero |
| 2. Generator families | N4 − N2 | ≥ 0.03 | Lower 95% confidence limit above zero |
| 3. Beyond MOS and detector scores | N6 − N5 | ≥ 0.02 | Lower 95% confidence limit above zero |

If a test fails its criterion, subsequent tests are reported as descriptive analyses.

## How to reproduce the analysis

Scripts are in `code/`. Commands below assume that the scripts and the input files are in the working directory.

### 1. Prepare the environment

Use a private computing environment for restricted data.

Tests 2 and 3 ran on Kaggle CPU notebooks with these versions, printed in the logs:

| Package | Version |
|---|---|
| scikit-learn | 1.6.1 |
| NumPy | 2.1.3 |
| SciPy | 1.16.3 |
| statsmodels | 0.15.0 |

The library paths in the log point to Python 3.13. Versions were not recorded for Test 1. We used the packages preinstalled on Kaggle and did not test a separate installation command.

The analysis uses WavLM-base, MiniLM, UTMOS22 strong and W2V2-AASIST.

- [WavLM-base](https://huggingface.co/microsoft/wavlm-base)
- [SpeechMOS](https://github.com/tarepan/SpeechMOS), version `v1.2.0`
- [W2V2-AASIST](https://huggingface.co/SpeechAntiSpoofingBenchmarks/W2V2-AASIST)

| Model | Identifier | Revision or weights |
|---|---|---|
| WavLM-base | `microsoft/wavlm-base` | Exact revision unverified |
| MiniLM | `sentence-transformers/all-MiniLM-L6-v2` | Exact revision unverified |
| UTMOS22 strong | `tarepan/SpeechMOS:v1.2.0` | `utmos22_strong_step7459_v1.pt` |
| W2V2-AASIST | `SpeechAntiSpoofingBenchmarks/W2V2-AASIST` | `c35ebb46ef941067989ae751d956479e640f6459`, file `w2v2-aasist.onnx` |

The SpeechMOS version identifies the code release. The supplied files
do not establish an immutable revision or checksum for the UTMOS
weights. The WavLM-base and MiniLM identifiers are specified without
pinned revisions.

The SpeechMOS source code is under the MIT License. We did not verify the license conditions of the UTMOS weights, so check them before reuse. This repository does not include the weights.

### 2. Download and verify the data

Download the listening records and MLAAD English synthetic speech from the sources above.

Verify the available revision identifiers and checksums. Record the exact versions used in your run.

Keep the listening records private. Store MLAAD audio only in temporary storage in a private Kaggle notebook. Do not save audio in notebook outputs or create a separate dataset containing it.

`code/vo2.py` downloads the listening data at the pinned revision, lists the MLAAD files, and draws clips at random with seed 0 until the 4.8 GB limit is reached. It needs a Hugging Face account that has accepted the MLAAD terms.

### 3. Prepare the analysis data

Match listening trials to audio files and transcripts. Apply the cleaning rules described above.

Load `vo_ho.csv` and check that every selected generator has a family assignment. Stop if any assignment is missing.

Preserve the original V2 selection separately from the cleaned family-split selection.

### 4. Extract features and reproduce V2

Recreate the WavLM-base and MiniLM features from the original sources. Use the original V2 sampling and preprocessing settings.

Run `code/vo2.py` in a private Kaggle notebook with Internet access and a secret named `HF_TOKEN`. It writes `tieng.npz` and `vo_du_doan.npz`, which must stay private. The transcript features `loi.npz` come from `trich_diem.py` with `--viec loi`.

Check audio and transcript coverage before reading model results. Reproduce the original V2 AUC values with an absolute difference below 0.001 before continuing.

### 5. Run the main family-split analysis

Use `phan_tich.py` to run Test 2 and the supplementary analyses.

Run the following command using the input directories that contain
the required files.

```bash
python phan_tich.py --vao THU_MUC_1 THU_MUC_2 --ra ket_qua/lan1 --da_kiem_log
```

Replace `THU_MUC_1` and `THU_MUC_2` with your input directory paths.
The script accepts one or more directories after `--vao` and uses the
first matching file in directory order.

| Required file | Contents |
|---|---|
| `data.csv` | Original listening records |
| `vo_ho.csv` | Generator family assignments |
| `tieng.npz` | Private V2 audio features |
| `vo_du_doan.npz` | Private V2 predictions |
| `loi.npz` | Private transcript features |

The script checks the SHA-256 hashes of `data.csv` and `vo_ho.csv`.
The expected SHA-256 hash of `vo_ho.csv` is
`dcc399f6c893b188df3593104f4fcb8276363fcdcc1b9594eacf8e5cc46d90c4`.

Before using `--da_kiem_log`, inspect the original V2 `/log` for
`hong` and `XONG VO2` and record the findings. The flag confirms that
this manual check has been completed.

The script performs technical checks and reproduces V2 before running
the requested analyses. The command above uses the default task list.
Some supplementary analyses require additional inputs, including
`diem_doan.csv`, `nhung_moi.npz` or `nhung_kiem.npz`.

Use a new output directory if the code, input files or checked library
versions have changed. Keep all trial-level prediction files matching
`dd_*.npz` private.

This command requires existing private feature and prediction files.

Use outer split seed 0 and inner split seed 1. Select regularization strength using four inner folds. Fit preprocessing steps using training data within each fold.

Repeat the relevant comparisons with outer split seeds 1–5 to assess variation across splits.

### 6. Extract MOS and detector scores

Use `trich_diem.py` to extract UTMOS22 strong scores and continuous W2V2-AASIST scores.

Process UTMOS clips individually. Check the direction of the detector scores using real and synthetic speech without using listener labels.

Use a private Kaggle notebook with Internet access enabled. Store your
Hugging Face access token in a Kaggle secret named `HF_TOKEN`. The
account must have access to MLAAD.

Place `trich_diem.py` in `/kaggle/temp/vo`. Run the following notebook
cell to configure the environment and locate any attached inputs.

```python
# So RIENG TU. Khong cong khai so nay va Output cua no (co diem theo tung doan). Bat Internet; may T4 hoac CPU deu chay.
import os, glob
from kaggle_secrets import UserSecretsClient
os.environ['HF_TOKEN']=UserSecretsClient().get_secret('HF_TOKEN')
os.makedirs('/kaggle/temp/vo',exist_ok=True)
VAO=' '.join(d for d,_,_ in os.walk('/kaggle/input')) if os.path.isdir('/kaggle/input') else ''   # gan Output phien truoc (va tieng.npz cua V2 neu co) de lam tiep
%cd /kaggle/temp/vo
```

ONNX Runtime is required for the detector. The scoring notebook checks
for it before extraction.

Run the transcript extraction cell.

```python
!python -u trich_diem.py --viec loi --tran_gb 8.1 --ra /kaggle/working/vo --vao $VAO 2>&1 | tee -a /kaggle/working/trich_loi.log
```

Run the audio scoring cell.

```python
!python -u trich_diem.py --viec tieng --tran_gb 8.1 --ra /kaggle/working/vo --vao $VAO 2>&1 | tee -a /kaggle/working/trich_tieng.log
```

The scoring run used MLAAD revision
`d7a7baa1300ad0170ad9b3dde7ea4f6f0cd1369f`. This revision applies to
scoring. The revision used for the Test 1 features was not recorded.

The script reconstructs the V2 clip list using seed 0 and does not
require `tieng.npz` for that reconstruction. It uses
`/kaggle/temp/vo_tam` for temporary files by default. The default
download limit is 7.8 GB, including model downloads. The recorded run used 8.1 GB.

The first 200 clips form a trial run. The script stops if more than
10% of these clips fail. Use `--chi_thu` to stop after the trial run.

To supply real speech for the detector direction check, use `--that`
with a directory containing real speech clips. The recorded scoring
command above does not include this argument.

The documented outputs include `loi.npz`, `diem_doan.csv`,
`nhung_moi.npz` and `nhung_kiem.npz`. Keep these files private.

To resume an interrupted run, attach the previous private notebook
output as an input and rerun the same cells.

The recorded scoring run processed all 12,416 clips with no failures.

Keep all clip-level scores private. Delete temporary audio files at the end of the session.

### 7. Run Test 3

Compare N6 with N5 using the same family splits and strict listener history as Test 2.

The recorded Test 3 notebook used the following private input layout.

| Directory | Files |
|---|---|
| `/kaggle/temp/vo/vao3` | `tieng.npz`, `vo_du_doan.npz`, `loi.npz`, `diem_doan.csv` |
| `/kaggle/temp/vo` | `data.csv`, `vo_ho.csv`, `phan_tich.py` |

The notebook linked the four private files from attached Kaggle inputs.
It downloaded `data.csv` from the pinned listening dataset revision and
verified its SHA-256 hash.

Before running the analysis, match the `k` values in `diem_doan.csv`
to the clip keys in `tieng.npz`. Check the number of matching rows,
the number of distinct keys, the coverage of `mos` and `do`, and the
values of `trang_thai`.

After completing the V2 log check, run the command used by the notebook
from the directory containing `phan_tich.py`.

```bash
python -u phan_tich.py --vao /kaggle/temp/vo/vao3 /kaggle/temp/vo --ra /kaggle/working/lan2 --da_kiem_log --viec kiem phep3 rq2 seed
```

This command requires the private V2 features, V2 predictions,
transcript features and clip-level scores. It requests the technical
checks, Test 3, RQ3 of the paper (task `rq2`) and the split-seed analyses. The script also runs
the V2 reproduction step first.

The Test 3 result file is `/kaggle/working/lan2/05_phep_3.json`.
The notebook captures the analysis log in
`/kaggle/working/phep3.log`.

The recorded command does not include `--chieu_da_kiem`. Use that flag
only after confirming with real speech that higher detector scores
indicate real speech. The supplied run information does not establish
that this check was completed.

**Test 3 passed its prespecified rule.** The direction of the detector score was not checked with real speech, so no directional claim is made about it.

### 8. Run the independent calculations

Use `kiem_doc_lap.py` to reproduce Test 2. Use `kiem_doc_lap_phep3.py` for Test 3 when the required scores are available.

Compare sample counts, absolute AUC values, ΔAUC and confidence intervals.

Each script first supports a self-test on synthetic data, then a run on the private inputs. The input folder must hold `data.csv`, `vo_ho.csv`, `tieng.npz` and `loi.npz`; Test 3 also needs `diem_doan.csv`.

```bash
python -X utf8 kiem_doc_lap.py --thu --ra out_selftest
python -X utf8 kiem_doc_lap.py --vao inputs --ra out_test2
python -X utf8 kiem_doc_lap_phep3.py --vao inputs --ra out_test3
```

Results are written to `ket_qua.json` in the output folder. The Test 3 script also writes `du_doan_doc_lap.npz`, which must stay private.

### 9. Run the additional analyses

Use `tinh_them.py` for the additional analyses based on saved predictions. Keep these results separate from the prespecified tests.

P8 to P14 run as Kaggle notebooks. First build the base notebooks, then the one you need:

```bash
cd code/notebook_builders
python -X utf8 dung_so_phan_tich.py
python -X utf8 dung_so_phep3.py
python -X utf8 dung_so_doc_lap.py
python -X utf8 dung_so_doi_chung.py   # P8
python -X utf8 dung_so_p13.py         # P13
```

Each script writes one or two `.ipynb` files in the same folder. The notebooks need the private inputs listed in Sections 5 and 7.

Publish only aggregate results.

## Computing resources

The original work used Kaggle CPU sessions for the main analyses and for MOS and detector scoring.

| Task | Hardware | Time |
|---|---|---|
| Test 1 with feature extraction | Kaggle CPU | 17,507 seconds, recorded run |
| Main analysis notebook including supplementary analyses | CPU | 14,543 seconds, recorded run |
| MOS and detector scoring | Kaggle CPU | about 11 hours, stopped at the time limit |

The original V2 audio download was limited to 4.8 GB. The ONNX detector model requires a 1.26 GB download. Additional storage is needed for model weights, temporary files and private intermediate results.

The recorded pipelines ran in Kaggle CPU notebooks. The Test 3 run of
`phan_tich.py` took 5,326 seconds and used approximately 1.6 GB of
peak RAM.

The scoring run processed 12,416 clips with no failures.

Complete CPU specifications, measured GPU memory use, total disk use
and peak RAM for the other runs are unavailable. The download limits
are not measurements of total disk use.

## Results

### Main comparisons

The confidence intervals below apply to ΔAUC. Absolute AUC values are reported separately for each model.

| Comparison | Baseline AUC | AUC with audio | ΔAUC | 95% confidence interval | Outcome |
|---|---:|---:|---:|---|---|
| Test 1, generator names | 0.570 | 0.640 | 0.069 | [0.049, 0.090] | Passed |
| Test 2, generator families | 0.566 | 0.627 | 0.061 | [0.036, 0.089] | Passed |
| Test 3, beyond MOS and detector scores | 0.573 | 0.630 | 0.057 | [0.031, 0.081] | Passed |
| Gradient boosting, generator families | 0.577 | 0.612 | 0.036 | [0.014, 0.061] | Supplementary |

Differences were calculated before rounding the individual AUC values.

For Test 1, the interval from resampling generators was [0.049, 0.090]. The interval from resampling listeners was [0.059, 0.081]. The wider interval determined the outcome.

Test 2 used 2,000 paired bootstrap samples with independent resampling of generator families and listeners. The mean difference across folds was 0.046.

Across five additional splits, the Test 2 improvement averaged 0.060 and ranged from 0.057 to 0.065.

Across five additional splits, the Test 3 improvement averaged 0.055 and ranged from 0.048 to 0.059.

A separately written implementation reached the same conclusion for Test 2 (0.061) and Test 3 (0.055). It scales the PCA block slightly differently and shares the same features, design and bootstrap draws, so it is a robustness check and not an independent confirmation.

In the planned one-time test on 3,004 reserved clips (3,689 rounds), the AUC rose from 0.556 to 0.614 with families left out, a gain of 0.058 [0.020, 0.105], and from 0.561 to 0.628 with generator names left out, a gain of 0.066 [0.026, 0.109]. All 99 generators and 1,298 of the 1,320 listeners also appear in the main data.

With equal weight for each family (post hoc), the Test 2 AUC rose from 0.567 to 0.618, a gain of 0.051 [0.009, 0.091]. The mean gain within folds was 0.046 [0.007, 0.074].

Post hoc checks: shuffled labels gave a mean AUC of 0.497 (baseline) and 0.495 (with audio), and a wider grid of C left the Test 2 and Test 3 improvements unchanged to three decimals.

Twelve simple acoustic features changed the baseline AUC by 0.006, with a 95% confidence interval of [−0.011, 0.022].

**Audio features improved prediction for generator families absent from training. Absolute discrimination remained modest, with an AUC of 0.627.**

### Differences between and within generators

Much of the estimated improvement appeared to come from differences between generators, but this share is imprecise.

| Analysis | Estimate | 95% confidence interval |
|---|---:|---|
| Within-generator ΔAUC | 0.0179 | [0.0009, 0.0387] |
| Gain retained after averaging by generator, P4 | 0.0480 | [0.0197, 0.0755] |
| Gain not retained after this averaging, P4 | 0.0131 | [−0.0009, 0.0311] |
| Share of the gain retained, P4 (not a decomposition) | 79% | [44%, 102%] |

W1 compared trials within 52 eligible generators. The baseline AUC was 0.5775 and the AUC with audio was 0.5955.

W1 met the prespecified rule at seed 0. Its lower confidence limit was close to zero. Only two of the five additional splits had a lower confidence limit above zero.

P4 was calculated after inspecting the main results. Its estimated share has a wide confidence interval.

The evidence for distinguishing individual clips from the same generator remains uncertain.

### Transcripts

Adding transcript features to the baseline changed AUC by −0.002, with a 95% confidence interval of [−0.012, 0.008].

Adding transcripts when audio features were already available changed AUC by −0.003, with a 95% confidence interval of [−0.007, 0.0003].

We found no clear improvement from transcript features in these comparisons.

### Human and detector responses

Across 54 generators, the Spearman correlation between human and detector error rates was 0.54, with a 95% confidence interval of [0.33, 0.70] by generator and [0.30, 0.70] by family.

This descriptive association applies to generator-level rates. The association was already known when the full analysis plan was written.

With continuous scores from W2V2-AASIST, the rank correlation across 53 generators was 0.39 [0.09, 0.71]. The score direction was not verified with real speech.

## Limitations

- Several statistics without audio features were inspected before the full analysis plan was locked.
- The study uses one listening game with self-selected participants. Players received feedback after each trial.
- Difficult generators were presented more often. The observed positive rate does not estimate real-world prevalence.
- The main family-split evaluation allows listeners to appear in training and evaluation folds. A supplementary analysis excluded overlapping listeners within the same game.
- V2 allows earlier responses to evaluated generators in listener history. It also allows related generators and repeated sentences across folds.
- Some generator family assignments have uncertain source information.
- The transcripts come from a limited set of books and readers.
- Most clips have only one listener response.
- All 12,416 audio files had a sampling rate of 22,050 Hz. The sampling-rate analysis could not test whether technical recording properties explained the improvement.
- Bootstrap intervals use saved predictions and exclude uncertainty from refitting the models.
- The training data of the original detector are only partly documented.
- The MLAAD revision used by Test 1 was inferred, not recorded.
- The 3,004 reserved clips come from the same study, the same generators, and largely the same listeners, so the test on them is not independent confirmation. It did not include the Test 3 comparison.
- The authors listened to the 40 planned clips jointly, not independently, so agreement between them cannot be reported.
- No independent external dataset has been evaluated.

The conclusions apply to the tested models, data and evaluation procedure. They do not establish that audio features cause listeners to make particular decisions.

## Responsible use

The code is released under the MIT License. The family table, figures, and aggregate results were derived from data under CC BY-NC 4.0 and are shared for noncommercial research. This repository contains no audio, transcripts, listening records, or trained models.

- Do not use the code or results to optimize synthetic voices for deceiving people.
- Do not use the models as audio deepfake detectors or authenticity verification systems.
- Do not use the results to assess, rank or profile individual listeners.
- Do not redistribute restricted audio, transcripts, individual listening records or private intermediate outputs.
- Do not treat a predicted score as evidence that a particular person will be deceived.

## Citation

The paper is an unpublished manuscript and has no DOI yet.

```bibtex
@unpublished{hoang2026deceive,
  title  = {Predicting Which {AI}-Generated Voices Deceive Human Listeners from Audio and Transcripts across Unseen Speech Generators},
  author = {Hoàng, Đức Trung and Nguyễn, Thanh Hào},
  year   = {2026},
  note   = {Unpublished manuscript, University of Economics Ho Chi Minh City. Code: \url{https://github.com/jimmm1008/unseen-tts-listener-deception}}
}
```

Please also cite the original listening dataset and MLAAD papers when using their data.


## Use of AI tools

Claude (Anthropic) wrote and ran the main analysis code. ChatGPT (OpenAI) wrote the second implementation from a specification, reviewed the code, and wrote the code for some of the additional analyses. The authors retain responsibility for the repository.
