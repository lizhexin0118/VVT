# Public Release Checklist

Before making this repository public:

- Confirm that all authors approve the code release.
- Add a code license selected by the authors.
- Add the final paired-significance bootstrap script used for the paper's dagger markers.
- Add the final human-evaluation aggregation/adjudication script.
- Add the final alpha/checkpoint-selection analysis scripts or provide the corresponding executable analysis.
- Run the Qwen3-VL helper against the actual model and a small real image/text batch on the target CUDA environment.
- Confirm that the training commands use the reported 2,500-update budget and alpha 0.15.
- Confirm that no private dataset, image archive, checkpoint, prediction dump, log, credential, or server-specific path is included.
- Check all third-party model, dataset, and baseline licenses.
