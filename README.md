# Bangla handwriting recognition

This PyTorch project converts a scanned handwritten Bangla page into a sequence of characters. A ResNet feature extractor encodes the image and a Transformer decoder predicts the transcription.

Adapted from [Ayan Ghosh’s Bangla OCR project](https://github.com/ayan-cs/bangla-ocr-transformer). See the research and dataset credits below.

## Transcribe one page

Use a fresh Windows environment. The single-page script uses Windows paths. Install compatible builds of PyTorch and torchvision for your hardware.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Supply these local files before running inference. Only load trusted checkpoints and tokenizers because deserialization can execute code.

| File | Purpose |
| --- | --- |
| `data/<image>` | Page to read, matching the image name in [inference_config.yaml](inference_config.yaml) |
| `Saved Checkpoints/<model_name>.pth` | Weights matching the configured model name |
| `Outputs/tokenizer.pk` | Character mapping from the same training run |

Run `.\.venv\Scripts\python.exe single_image_inference.py`. The predicted text prints in the terminal.

## Train and evaluate

1. Follow the [dataset layout](docs/dataset.md) to populate `raw_data/`. Create an empty `data/` directory.
2. Review [preprocess_notebook.py](preprocess_notebook.py) before running it. **It removes existing Train and Validation splits.** Use a fresh working copy and retain the original images separately.
3. Set the batch size and model dimensions in [train_config.yaml](train_config.yaml). From the activated environment run `python main.py train`.
4. Set the resulting checkpoint name in the inference configuration and run `python main.py inference` against the validation split.

[Model](model.py) · [Tokenizer and data loading](services.py) · [Training loop](train_model.py) · [Validation](inference.py)

## Research and dataset credits

*A. Ghosh, "Towards Full-page Offline Bangla Handwritten Text Recognition using Image-to-Sequence Architecture," 2023 IEEE Silchar Subsection Conference (SILCON), Silchar, India, 2023, pp. 1-6, doi: 10.1109/SILCON59133.2023.10404241.*

*Bongabdo. (2023). UCI Machine Learning Repository. https://doi.org/10.24432/C5XK7S.*
