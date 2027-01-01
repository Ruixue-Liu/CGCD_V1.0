# CGCD v1.0 · Cross-domain battery SOH estimation

The **conditional generative cross-domain (CGCD)** framework estimates battery state of health (SOH) from partial cycling data. It transfers what it learns from labeled source cells to a new battery population without using target SOH labels for training or model selection.

## CGCD framework

![CGCD framework showing the shared temporal backbone, current-conditioned CVAE, SOH estimator and conditional domain discriminator, with details of the encoder and two-stage training](docs/images/CGCD.png)



## An example of the MIT → HUST experiment

The [example notebook](Demo_S_NE_T_EES22.ipynb) uses MIT as the labeled source (`NE17`) and HUST as the target (`EES22`). Target valiadation MAE values are only computed for visualization, not for model selection. The model checkpoint is selected based on the lowest proxy score on the target validation split. 

## Data and cell splits

The MIT → HUST experiment uses three response channels (voltage, voltage difference and capacity difference) and a separate, time-aligned current sequence. Each window covers one partial cycle (paper, Sections 3.1–3.2). Please cite the original datasets when using these data.

| Domain | Original data | Cell assignments |
| --- | --- | --- |
| Source · MIT | [Severson et al., MATR](https://data.matr.io/1/) · [authors' data guide](https://github.com/rdbraatz/data-driven-prediction-of-battery-cycle-life-before-capacity-degradation) | [MIT_split.csv](splits/MIT_split.csv) |
| Target · HUST | [Yuan, Ma and Xu, Mendeley Data, version 2](https://data.mendeley.com/datasets/nsc7hnsg4s/2) | [HUST_split.csv](splits/HUST_split.csv) |

The CSV files assign cells to training, validation and test sets. Keep all examples from a given cell in its assigned split. The [ISU-ILCC](splits/ISU_ILCC_split.csv) and [Oxford](splits/Oxford_split.csv) files provide additional splits for other experiments.

### Local file layout

The [data loader](data/data_loader.py) reads the following files. If you prepare your own arrays, use the same layout. The release omits raw measurements and preprocessing scripts.

```text
data/MIT_to_HUST/original/
├── manifest.json
├── development/
│   ├── source_train.pkl
│   ├── source_valid.pkl
│   ├── target_train.pkl
│   └── target_valid.pkl
├── test_inputs/
│   ├── source_test.pkl
│   └── target_test.pkl
└── evaluation_labels/
    ├── target_train.pkl
    ├── target_valid.pkl
    └── target_test.pkl
```

Use `valid` in filenames for cells marked `validation` in the CSV files. Only load pickle files you created or trust.

| Files | Python object per file | Shapes for the example |
| --- | --- | --- |
| Source inputs | `[x, current, soh]` | `[N, 100, 3]`, `[N, 100, 1]`, `[N, 1]` |
| Target inputs | `[x, current]` | `[N, 100, 3]`, `[N, 100, 1]` |
| Target evaluation labels | `soh` | `[N, 1]` |

Use floating-point NumPy arrays. Each split has its own sample count `N`. Match the target label order to its input file. Keep the channel order and time axis consistent across domains. The training and validation loaders drop incomplete batches, so each needs at least 32 examples with the default batch size.


### SOH scaling

The notebook expects normalized labels. For SOH expressed as a fraction, use `y = (SOH - 0.9) / 0.1`. A fraction of 0.8 maps to −1 and 1.0 maps to +1. Convert estimation to percent with `SOH_percent = 90 + 10 * y`. The notebook reports MAE and RMSE after this conversion, in percentage points.

## Training and model selection

The notebook uses seed 26 and a batch size of 32. The two stages follow Fig. 1(c) and Section 2.6 of the paper.

| Stage | Objective | Checkpoint selection |
| --- | --- | --- |
| 1. Source pretraining (50 epochs) | Minimize source SOH mean squared error (MSE) and reconstruct source features. | Lowest source validation MSE (`stage1_best.pth`) |
| 2. Unsupervised adaptation (up to 100 epochs) | Retain source supervision, regularize the CVAE in both domains, align SOH-conditioned features and constrain the range and spread of target estimation. | Lowest [proxy score](training/evaluation.py) (`stage2_best.pth`) |

**SOH conditioning.** The work describes conditioning on measured source SOH and estimated target SOH. In v1.0, [the model](models/model.py) uses detached within-batch ranks of predicted SOH in both domains. The [conditional discriminator](models/adaptation.py) also receives current features. Measured source SOH supervises the regression loss.

**Target-label-free selection.** The proxy score tracks domain alignment and agreement between the student and its exponential moving average (EMA) teacher on target validation cells. It penalizes early checkpoints and nearly constant target estimation. 

The paper reserves target SOH labels for post-hoc evaluation. The example notebook also reports target validation errors during training. These labels do not affect gradients, early stopping or checkpoint selection. Held-out target test cells play no role in adaptation or model selection.

## Use your own data loaders

Pass four nonempty, re-iterable loaders yielding `(x, current, soh)` as float32 tensors. For a batch of size `B`, use shapes `[B, T, C]`, `[B, T, 1]` and `[B, 1]`. Set `input_channels=C` and use at most 5,000 time steps. For source-only training, omit both target loaders.

```python
from config import get_config, seed_everything
from models import HybridConditionalSOHModel
from training import TwoStageTrainer

config = get_config(seed=26, input_channels=3, show_plots=False)
seed_everything(config["seed"])
trainer = TwoStageTrainer(HybridConditionalSOHModel(config), config)
# Supply your own loaders or use the four loaders defined in the notebook.
model, history = trainer.train(
    source_train_loader=src_train_loader,
    source_val_loader=src_valid_loader,
    target_train_loader=tgt_EES22_train_loader,
    target_val_loader=tgt_EES22_valid_loader,
)
```

Without a `save_dir` override, [get_config()](config.py) creates a timestamped path under `experiments/`. For target prediction, call `model.eval()` and then `model(x, current, mode="inference", domain="target", stage="Inference")["soh"]` under `torch.no_grad()`. The default `stage="SourceTraining"` samples the latent posterior even in evaluation mode.

## Code guide

| Paper section | Implementation |
| --- | --- |
| 2.1 · Inputs and labels | [data_loader.py](data/data_loader.py) loads response windows, current profiles and SOH labels. |
| 2.2 · Overall framework | [model.py](models/model.py) connects the representation, estimation and alignment modules. |
| 2.3 · Condition-aware latent representation | [backbone.py](models/backbone.py), [encoder.py](models/encoder.py) and [generator.py](models/generator.py) implement temporal features, current conditioning and the CVAE. |
| 2.4 · SOH-conditioned alignment | [adaptation.py](models/adaptation.py) implements the latent mapper, gradient reversal and conditional discriminator. |
| 2.5 · SOH estimator | [estimation.py](models/estimation.py) combines shared regression, condition correction and domain-specific calibration. |
| 2.6 · Two-stage training | [trainer.py](training/trainer.py), [optimization.py](training/optimization.py), [losses.py](training/losses.py) and [schedules.py](training/schedules.py) define the training loop, parameter updates and objectives. |
| 2.7 · Model selection | [evaluation.py](training/evaluation.py), [metrics.py](training/metrics.py) and [checkpoints.py](training/checkpoints.py) handle validation, early stopping and checkpoint selection. |
| 3.2 · Experiment settings | [config.py](config.py) defines defaults. The [notebook](Demo_S_NE_T_EES22.ipynb) sets the experiment parameters and [plots.py](training/plots.py) generates training figures. |
