
[Tandem code](https://github.com/tayebiarasteh/tandem)

This repository contains the analysis code of the paper. The code measures shared misses, catch rates, and the pair sensitivity and pair false positive rate of human annotators and AI readers on medical images. It also relates the training factors of chest radiograph models and the model families of generalist vision-language models to shared misses.

## Installation and configuration

Clone the repository and install the packages used by the selected modules. The shared dependencies are NumPy, pandas, SciPy, scikit-learn, PyYAML, tqdm, joblib, and openpyxl. Image and model modules use PyTorch, torchvision, transformers, timm, Pillow, OpenCV, pydicom, SimpleITK, MONAI, open-clip-torch, and TorchXRayVision. Model access uses huggingface-hub, httpx, OpenAI, and gdown. Some public encoders require their authors' packages, including CONCH, lighter_zoo, and health-multimodal.

Set the directory placeholders in `config/config.yaml` to the locations of your datasets, checkpoints, stored answers, and outputs. Credentials default to null, and the names of environment variables are configurable. Data and model weights must be obtained from their original providers under their access terms.

The functions for reader scoring, calibration, and pair analysis take a configuration path. Functions that compare reader panels also accept a panel callable, such as `readers_cxr.public.chest_readers`, or a callable returning `readers.panel.readers_of` for the requested modality. Score readers and cache paths are supplied by the corresponding reader module. The functions below can be selected according to the analysis required.

| Analysis | Implementation |
|---|---|
| Dataset preparation and independent reference construction | `data_loader.references.main_build_references`, `data_loader.preprocess_downloads.main_preprocess_download`, and `analysis.designs` |
| Image embeddings | `encoders.extract_embeddings.main_extract` |
| Public chest readers and fitted heads | `readers_cxr.public.main_cxr_public_reads`, `readers_cxr.heads.main_cxr_heads`, and `readers_cxr.leaderboard.main_leaderboard_reads` |
| Head CT readers | `readers_ct.ct_a.main_train_ct`, `readers_ct.ct_a.main_read_ct`, and the feature and head functions in `readers_ct.ct_frozen` |
| Histopathology heads | `readers_other.heads.main_modality_heads` |
| Generalist model scores | `readers_cxr.vlm.main_vlm_reads` and `readers_other.stored_vlm.main_stored_vlm_reads` |
| Operating points, the minimum AUROC, and reader levels | `analysis.operating_points.main_operating_points` |
| Shared-miss odds ratios and comparisons of pair types | `analysis.pairs.main_dependence`, using the reference observations in `analysis.pair_cells` and statistics in `analysis.dependence` |
| Catch rates and pair sensitivity and false positive rates | `analysis.double_reading.main_double_reading` |
| Groups of readers: the share of positive cases missed by every member and its observed-to-expected ratio | `analysis.groups.main_groups` |
| Evaluation of controlled models and regression on the training factors | `readers_cxr.controlled.main_controlled_reads`, `readers_cxr.heads.main_controlled_heads`, and `analysis.cause.main_cause` |
| Predictors of shared misses that need no labels, the delete-one-reader jackknife, and the gains of the pairing rule | `analysis.pairing_rule.main_pairing_rule` |
| Tests of the catch-rate differences, non-inferiority, comparisons of groups of three, and the chosen AI pair | `analysis.rules.rule_tables` |
| Further analyses with other operating points, references, readers, labels, and views, and the difficulty analysis | `analysis.robustness.main_robustness` |
| One-sided case bootstrap tests of independence, the reader jackknife of the predictor correlations, and comparisons on common eligible cases | `analysis.local_validation.main_local_validation` |
| Comparisons with a fixed first reader on common reference observations, with all eight combinations of means and medians | `analysis.anchored_partners.main_anchored_partners` |
| Regressions on the training factors without the randomly initialized models and without the models of the second recipe | `analysis.training_sensitivity.main_training_sensitivity` |
| Pairing gains with the cases resampled and with the cases and the findings resampled together | `analysis.pairing_case_bootstrap.main_pairing_case_bootstrap` |
| Alternative sensitivity-matched thresholds with all finite calibration scores as candidates | `analysis.threshold_candidates.main_threshold_candidates` |
| Matched comparisons of shared-miss odds ratios with a fixed first reader | `analysis.matched_odds.main_matched_odds` |
| Comparisons of pair types with AI pairs trained on no common dataset | `analysis.disjoint_training.main_disjoint_training` |
| Comparisons of pair types with references on which all drawn held-out annotators agree | `analysis.unanimous_reference.main_unanimous_reference`, with the reference designs `agree_3` and `agree_5` of `analysis.designs` |
| Minimum miss counts in the comparisons with a fixed first reader | `analysis.anchored_partners.main_anchored_partners` |
| Regressions on the training factors with three indicators for the use of reports, and case resampling for the regression coefficients and the predictor correlations | `analysis.case_uncertainty.main_case_uncertainty` |
| Catch-rate comparisons under the alternative sensitivity-matched thresholds | `analysis.paired_thresholds.main_paired_thresholds` |
| Catch-rate comparisons after individual and joint dataset omissions | `analysis.dataset_omission.main_dataset_omission` |
| Multiplicity correction | `Inference.report_utils.add_fdr`, `analysis.pairs.summaries_over_sets` for the summaries that are corrected over their sets, and `analysis.fdr.main_fdr` |
| Dataset counts, calibration summaries, and counts of the reader panel | `reported.context.main_context` |
| Counts per finding, calibration AUROC per reader, misses of the first readers in the comparisons with a fixed first reader, and changes under the alternative thresholds | `analysis.reported_summaries.main_reported_summaries` |
| Images and patients of every dataset used in the study | `reported.study_data.main_study_data` |

The `reported` package computes the numerical summaries used in the manuscript. Its `human_pairs`, `after_annotator`, `after_ai`, `dependence`, `training_factors`, `pairing_rule`, and `further_analyses` modules each expose a `main_` function with the same name. These functions accept a directory containing the normalized analysis tables (`tandem_statistics.csv`, `tandem_metrics.csv`, `tandem_context.csv`, and `tandem_rules.csv`) and a destination for plain result tables. The `analysis.reported_summaries.reported_summaries` function takes the same two directory arguments and also reads `tandem_coverage.csv`. Its entry point `main_reported_summaries` takes a configuration path. The underlying quantities are produced by the analysis functions above. The reporting modules apply the filters, comparisons within findings, and summaries over readers and findings used in the paper.

## Inputs

The analyses read the following inputs, which the user supplies.

| Input | Required contents and consumer |
|---|---|
| Generalist question manifests | `data_loader.sources.question_sets` reads `manifest_<question-set>.csv` with `question_id`, `dataset`, `case_id`, `group_id`, `finding`, and binary `label`. Question identifiers and case/finding pairs must be unique within a source. |
| Skin diagnosis tables | For the ISIC 2019 and PAD-UFES-20 malignancy questions, `data_loader.sources.skin_reference` derives reference labels from the original diagnosis tables named by `isic_groundtruth_csv` and `pad_metadata_csv`. Melanoma, basal cell carcinoma, and squamous cell carcinoma are positive, and actinic keratosis is negative. |
| Generalist model registry | CSV columns `model` and `hf_id`, matching all 38 metadata entries of `readers.panel.STORED_VLMS`. `STORED_ARTIFACTS` records the served repository or local conversion of each model. |
| Stored generalist probabilities | One JSONL per question set, model folder, and condition, with `question_id`, `label`, `served_model`, and `p_yes` in [0, 1] for every question. `readers_other.stored_vlm` validates identities and labels. |
| Controlled model checkpoints | Each model of the first recipe is a folder with `done.flag` and either `model.pt` or a Hugging Face model. Each model of the second recipe is a `.pt` file with `state_dict` and `backbone_hf_id`. `readers_cxr.controlled.controlled_models` builds their paths from the configuration. |
| Training lists of the controlled models | `reported.study_data` reads the two CSV files named under `study_data.training_lists`: the MIMIC-CXR radiographs with `image_key` (the path of the JPEG file) and `subject_id`, and the TAIX-Ray radiographs with `image_id` and `subject_id`. Each lists every radiograph used to train a controlled model. |
| Normalized manuscript tables | `tandem_statistics.csv`, `tandem_metrics.csv`, `tandem_context.csv`, and `tandem_rules.csv` are inputs to `reported`. They combine the outputs of the analyses above. |

The analyses of `analysis.local_validation`, `analysis.anchored_partners`, `analysis.matched_odds`, `analysis.training_sensitivity`, `analysis.pairing_case_bootstrap`, `analysis.case_uncertainty`, `analysis.threshold_candidates`, and `analysis.paired_thresholds` write their results with their build parameters under `analysis_validation/` and validate them before resuming.

## Citation

If you use this repository, please cite our paper:

```bibtex
@article{arasteh2026tandem,
  title  = {AI readers of medical images share more misses with each other than with human readers},
  author = {Tayebi Arasteh, Soroosh and Nebelung, Sven and Truhn, Daniel},
  year   = {2026}
}
```

## License

MIT License. See `LICENSE` for details.
