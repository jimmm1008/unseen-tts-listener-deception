# Reproducibility checklist

This checklist covers the experimental plan, version 1.0, and the results log through 27 December 2026.

## Status definitions

| Status | Meaning |
|---|---|
| Yes | The available records document completion of the item. |
| Partly | Some requirements are complete, but gaps or limitations remain. |
| No | The item is missing or has not been completed. |
| Pending | The work is planned or in progress, with no final result available. |

The plan and the log are kept by the authors and are not part of this repository. V2 is Test 1.

**Plan** refers to the numbered sections of the experimental plan. **Log** refers to the named entries in the results log. A planned procedure alone does not establish that it was completed.

## 1. Data and cleaning

| Item | Status | Evidence |
|---|---|---|
| Original data sources identified | Yes | Plan §§4, 19. Both Hugging Face datasets are identified. |
| Dataset licenses and access conditions documented | Yes | Plan §§4, 19. Both datasets use CC BY-NC 4.0. MLAAD requires access approval. |
| Full dataset revisions and checksums recorded | Partly | README, Data. The listening data and the scoring download are pinned. The Test 1 revision was inferred. |
| Exact MLAAD revision used by V2 verified | Partly | README, Data versions. Inferred from later logs and the last-modified date; not recorded during the run. |
| Observation unit and target defined | Yes | Plan §2. Each observation is one listening trial. |
| Exclusion rules documented | Yes | Plan §4 and Log, correction at 18:53. |
| Repeated trials removed from the cleaned analysis | Yes | Plan §4 and Log, correction at 18:53. The original V2 retained repeated trials. |
| Cleaned sample counts reported | Yes | Log, correction at 18:53 and independent Test 2 check. |
| Original V2 technical validity checks passed | Yes | Plan §5 and Log, V2 results at 22:57. All five checks passed before AUC inspection. |
| Data counts after every selection step reported | Yes | `results/table_5_data_flow.csv` and Section 4.1 of the paper. |
| Duplicate audio and transcript keys checked | Yes | Log, P8. Audio and transcript keys were unique. |
| Audio duration differences against source metadata reported | Yes | Log, Test 3. No clip differed by more than 0.05 seconds. |
| Generator family mapping documented | Yes | Plan §6 and `vo_ho.csv`. The mapping covers 100 generators in 54 families. |
| All family assignments verified against primary sources | Partly | Plan §§6, 22. Some assignments remain uncertain. |

## 2. Data splits and leakage prevention

| Item | Status | Evidence |
|---|---|---|
| V2 generator-name split documented | Yes | Plan §6 and Log, V2 results. Ten outer folds grouped by generator name. |
| Test 2 generator-family split implemented | Yes | Plan §6 and Log, Test 2 results. Ten outer folds grouped by family. |
| Training sentences shared with the evaluation fold removed in Test 2 | Yes | Plan §6 and Log, Test 2 and S1 results. |
| Strict listener history used in Test 2 | Yes | Plan §6 and Log, Test 2 results. Responses to evaluated families are excluded from history. |
| Strict history and sentence filtering applied to inner folds | Partly | Plan §6 specifies both requirements. A separate implementation audit is not recorded. |
| V2 protected against all known history and sentence overlap | No | Plan §§6, 17. V2 retains online history and allows repeated sentences across folds. |
| Listener overlap disclosed | Yes | Plan §6. The main evaluation permits listener overlap. |
| Evaluation with both unseen listeners and unseen families | Yes | Log, remaining supplementary results, D5. ΔAUC 0.058 [0.033, 0.086]. |
| Alternative generator family definitions tested | Yes | Log, remaining supplementary results. The 60-family and 53-family analyses are reported. |
| Identifiers excluded from predictive inputs | Partly | Plan §4 specifies the restriction. A complete feature audit is not recorded. |
| Evaluation on previously unused audio clips | Yes | Run once. Gain 0.058 [0.020, 0.105] with families left out. Same study, same generators, largely the same listeners. |
| Evaluation on a separate external dataset | No | Plan §§14, 22. No external dataset has been evaluated. |

## 3. Models and hyperparameter selection

| Item | Status | Evidence |
|---|---|---|
| Model inputs and comparison pairs defined | Yes | Plan §§3, 7. |
| Audio and transcript preprocessing described | Yes | Plan §§7, 17 and Log, V2 method locked at 17:57. |
| Frozen audio encoder specified | Yes | Plan §7 and Log, V2 method. WavLM-base was used without fine-tuning. |
| Logistic regression search grid documented | Yes | Plan §8. Six candidate values of C are specified. |
| Boosting search grid documented | Yes | Plan §8. Six configurations are specified. |
| Training-only hyperparameter selection | Partly | Plan §§8, 17. The V2 procedure was reviewed. Complete fold-level records for all analyses are unavailable. |
| Training-only scaling, PCA and history smoothing | Partly | Plan §§8, 17. The procedures are specified, but complete verification across all runs is missing. |
| Selected hyperparameters reported for every fold | No | Plan §§8, 20 request these records. They are absent from the supplied results log. |
| Search-grid boundary choices and convergence warnings reported | Partly | Paper, Section 4.5. Boundary counts are reported for the baselines of Tests 2 and 3. A complete table for every model is not included. |
| Padding sensitivity of WavLM features checked | Yes | 200 clips, one at a time versus padded batches: median correlation 1.000, lowest 0.997. |
| Sampling-rate control evaluated | Partly | Log, independent Test 2 check. All files had the same sampling rate, so A4 was uninformative. |

## 4. Random seeds and uncertainty

| Item | Status | Evidence |
|---|---|---|
| Main outer and inner split seeds specified | Yes | Plan §6. Outer seed 0 and inner seed 1. |
| Additional split seeds evaluated for Tests 1 and 2 | Yes | Plan §10 and Log, five-seed results. Seeds 1–5 were evaluated. |
| Additional split seeds evaluated for Test 3 | Yes | Seeds 1 to 5: 0.048 to 0.059. |
| Bootstrap procedure and seed specified for family comparisons | Yes | Plan §10. Paired two-way bootstrap, 2,000 samples, seed 0. |
| V2 generator and listener bootstrap intervals reported | Yes | Log, V2 results. Both intervals are available. |
| Additional two-way V2 bootstrap interval reported | Yes | 0.046 to 0.096. |
| Test 2 two-way bootstrap interval reported | Yes | Log, Test 2 results. ΔAUC 0.061 [0.036, 0.089]. |
| Test 3 bootstrap interval reported | Yes | 0.057 [0.031, 0.081]. |
| Variation across splits reported separately from confidence intervals | Yes | Log, five-seed results and P1–P7. |
| Uncertainty from model refitting included | No | Plan §10. Bootstrap intervals use fixed predictions. |
| Statistical power limitations documented | Yes | Plan §10. The estimates are approximate planning calculations. |
| Within-generator sensitivity to split choice reported | Yes | Log, P1–P7. W1 had a positive lower confidence limit in two of five additional splits. |

## 5. Baselines, metrics and results

| Item | Status | Evidence |
|---|---|---|
| Positive rate and constant baseline documented | Yes | Plan §§2, 7 and Log, cleaned data and P7. |
| Listener-history baseline evaluated | Yes | Log, V2 results. AUC 0.563. |
| Duration and transcript baseline evaluated | Yes | Log, V2 and Test 2 results. |
| Audio-only model evaluated | Yes | Log, V2 results. AUC 0.620. |
| Original detector decision baseline evaluated | Yes | Log, V2 results. AUC 0.523. This comparison has different model inputs. |
| Nonlinear baseline evaluated | Yes | Log, supplementary results at 02:05. Boosting ΔAUC 0.036 [0.014, 0.061]. |
| MOS and continuous detector baseline evaluated | Yes | AUC 0.573. |
| Comparison beyond MOS and detector scores completed | Yes | AUC 0.573 to 0.630, gain 0.057 [0.031, 0.081]. |
| Previously published comparison models reproduced | No | Plan §22. SSL-MOS and LDNet were not reproduced. |
| Absolute AUC and ΔAUC reported for completed main tests | Yes | Log, V2 and Test 2 results. |
| Mean fold-level AUC differences reported | Yes | `results/table_7_main_tests.csv`. |
| Average precision, Brier score and log loss reported | Yes | `results/table_8_additional_metrics.csv`. |
| Precision and recall at the highest-scoring 20% reported | Yes | `results/table_8_additional_metrics.csv`. |
| Calibration analysis reported | Partly | Paper, Section 4.3. The highest of ten groups is reported in numbers; the others are described in words. |
| Transcript contribution evaluated separately | Yes | Log, five-seed and supplementary results, A2. No clear improvement was found. |
| Within-generator and between-generator results reported | Yes | Log, W1–W3 and P4. The within-generator evidence is sensitive to split choice. |
| Human and original detector association reported | Yes | Plan §13 and Log, RQ2(a), which is RQ3 of the paper. The association was known before the full plan. |
| Human and open detector association reported | Yes | Correlation 0.39 [0.09, 0.71] by family. The score direction was not verified. |
| Planned supplementary analyses completed | Partly | Paper, Sections 4.4 and 4.5, and Table S1. The listening review was done jointly, not independently. |
| Blinded listening error analysis completed | Partly | The authors listened to 40 clips together, without scores or group labels. The plan required independent listening. Section 4.6 and Section S3. |

## 6. Independent checks

| Item | Status | Evidence |
|---|---|---|
| V2 numerical reproduction completed | Yes | Log, Test 2 results. Maximum difference was 2.1 × 10⁻⁸, below the tolerance of 0.001. |
| Independent Test 2 implementation completed | Yes | Log, independent Test 2 check. Separate code was written from the specification without access to the original code or results. |
| Independent Test 2 sample counts matched | Yes | Log, independent Test 2 check. All five sample counts matched. |
| Independent Test 2 AUC comparison reported | Yes | Log, independent Test 2 check. Main ΔAUC 0.0612 and independent ΔAUC 0.0613. |
| Small numerical differences fully explained | Partly | The second implementation also scales each PCA component. This is the known difference; no separate test was run. |
| Independent W1 discrepancy disclosed | Yes | Log, independent Test 2 check. The estimated difference was 0.0179 in the main implementation and 0.0169 in the independent implementation. |
| Independent Test 3 calculation completed | Yes | Gain 0.055 [0.029, 0.080], compared with 0.057 in the main code. |
| Independent validation with new data completed | No | Plan §§1, 14, 22. The independent calculations reuse the same observations. |

## 7. Prespecification and analyses added after seeing results

| Item | Status | Evidence |
|---|---|---|
| Prior inspection of the data disclosed | Yes | Plan §§1, 23. Several statistics were known before the full plan. |
| Main comparison order and thresholds documented | Yes | Plan §3. Tests 1–3 have fixed comparisons and decision rules. |
| Timing of the V2 audio comparison documented | Yes | Plan §1 and Log, V2 method at 17:57. Audio AUC values were unavailable at that time. |
| Complete plan lock timestamp and file hashes recorded | Yes | Locked on 26 December 2026 at 19:02 with SHA-256 hashes. |
| Timing of V0, V1 and the original threshold resolved | Yes | Paper, Table 4. Thresholds were written at 17:48:02 and results were saved at 17:48:27. |
| RQ3, original detector, identified as previously inspected | Yes | Plan §§1, 13. The original detector association was already known. |
| P1–P7 identified as additional analyses | Yes | Log, P1–P7. These analyses followed inspection of the main results. P6 was addressed by the independent sampling-rate check. |
| P8 identified as an additional analysis | Yes | Log, P8. The alternative history calculation was evaluated after inspecting results. |
| Original Test 2 estimate retained after P8 | Yes | Log, P8. The official estimate remains 0.0612. |
| Post-result analyses separated from the main decision rules | Yes | Plan §§3, 15 and Log, P1–P8. |
| Complete record of changes and omitted analyses | Yes | Table S1 in the supplement. |

## 8. Software, hardware and execution

| Item | Status | Evidence |
|---|---|---|
| Main analysis scripts identified | Yes | Repository file list. |
| Complete Python and dependency versions recorded | Partly | README, Section 1. Recorded for Tests 2 and 3, not for Test 1. |
| Full source-code revisions recorded | Partly | Log, Test 2 and independent check. Some code identifiers are recorded. A complete revision list is missing. |
| Full model revisions recorded | No | Plan §17 identifies missing model pins. |
| Tested installation commands supplied | No | No verified installation procedure is recorded. |
| Complete execution commands and input configuration supplied | Partly | README, Sections 4 to 9. Private inputs must be recreated first. |
| Public procedure for recreating the original audio subset | Partly | Log, V2 method and Plan §§17, 19. The sampling seed and storage limit are known. Complete reconstruction instructions are missing. |
| Hardware requirements documented | Partly | Plan §18 identifies CPU and GPU resources. Peak memory and complete hardware details are missing. |
| Runtime measurements reported | Yes | README, Computing resources. |
| End-to-end reproduction from the public repository verified | No | Plan §§19, 22. Private inputs must be recreated, and complete execution instructions remain unavailable. |

## 9. Limitations, ethics and human data

| Item | Status | Evidence |
|---|---|---|
| Study population and task limitations documented | Yes | Plan §§2, 4, 10. Participants were self-selected and received feedback during the game. |
| Sampling and prevalence limitations documented | Yes | Plan §4. Difficult generators were presented more often. |
| Language, text and generator coverage limitations documented | Yes | Plan §§4, 22. |
| Limits of individual clip prediction disclosed | Yes | Log, W1–W3, independent Test 2 check and P1–P7. |
| Causal interpretation avoided | Yes | Plan §§2, 15 and README, Limitations. |
| Restricted data handling rules documented | Yes | Plan §19. Audio must remain temporary and private. Individual records and derived predictions must remain private. |
| Public release limited to code, family mapping and aggregate results | Yes | Plan §19 and README, Repository contents. |
| Final public repository privacy audit completed | Pending | Plan §19 requires checks before sharing. No completed release audit is recorded. |
| Consent and original human-data collection procedures verified | No | The available records identify the original dataset. They do not document verification of its consent procedures. |
| Ethics review or exemption for secondary analysis documented | No | No separate review was sought, because the study used only public, anonymized data. See the Ethics statement in the paper. |
| Model weight licensing fully verified | Partly | Plan §7. The UTMOS weight license remains unresolved. |
| Misuse restrictions stated | Yes | README, Responsible use. Restrictions cover deceptive voice optimization, detector use and individual assessment. |
| Data source attribution provided | Yes | Plan §§4, 19 and README, Data. |
| Complete paper citation supplied | Partly | README, Citation. The paper is unpublished and has no DOI. |

## Overall assessment

All three main tests met their prespecified criteria. The second implementation reached the same conclusion for Tests 2 and 3, but it shares features, splits, and bootstrap samples with the main code.

The evidence is stronger for differences between generators than for differences between clips from the same generator. Transcripts showed no clear benefit.

The family-level gain was repeated in a planned one-time test on 3,004 reserved clips from the same study. This is not independent confirmation.

**Still open:** evaluation on an external dataset.

Full reproduction requires private inputs to be recreated from the original sources. It has not been tested end to end from this repository.
