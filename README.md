# Neural Organoid Electrophysiology

Analysis of extracellular recordings from a human neural organoid, using the open dataset of Acha et al. (2026), [DANDI:001336](https://dandiarchive.org/dandiset/001336). The organoid (subject SO1) was recorded with a three-electrode shell MEA on seven days over three weeks, before and after electrical stimulation.

The analysis asks two questions: does a stimulation train change spontaneous activity in the following minute, and how does baseline activity look across recording days? It uses [SpikeInterface](https://github.com/SpikeInterface/spikeinterface) for signal processing and spike detection and [specparam](https://github.com/fooof-tools/fooof) for spectral fits.

## Data preparation

The dataset needed two corrections before any analysis (notebook 05):

- The signals are stored as volts but the values are millivolts (the quantization step is the 0.195 µV step of the Intan amplifier); all analyses use µV.
- The file labels do not say when the organoid was stimulated, and on some days the stimulation is inside the "PreStim" file. Each stimulation train (10 pulses at 5 Hz) was located from the signal itself, and stimulation pulses, amplifier saturation and slow artifacts were masked.

## Results

**Spike activity before and after stimulation.** Following the three-window design of Wagenaar et al. (2006), the change in event rate across the stimulation train was compared with the change between two windows without stimulation. Across the seven days the two did not differ (paired t-test, p = 0.89): the train did not change spiking more than it changes spontaneously.

<img src="results/figures/SO1/06a_event_rate_induced_vs_spontaneous.png" width="420">

**Power spectra across days.** The spectra show a clear 1/f background between 2 and 45 Hz but no oscillatory peaks, only narrow interference lines. The aperiodic exponent and offset, fitted with specparam, are stable on two electrodes; the third (West) varies from day to day, which points to variability at that recording site rather than in the whole organoid.

<img src="results/figures/SO1/07d_aperiodic_parameters_across_days.png" width="760">

**Spectral change after stimulation: a recording artifact.** Exponent and offset increased after the train on all seven days (p = 0.01 and p < 0.01). The change halved between the first and the second half of the post-stimulation window and was not accompanied by any change in spiking, which points to the slow recovery of the electrodes after the pulses rather than to the tissue. This part is kept as an example of checking a significant result before interpreting it.

<img src="results/figures/SO1/07f_aperiodic_early_vs_late_post.png" width="620">

These results describe a single organoid recorded over 23 days; the dataset was collected to demonstrate the recording device, not to study stimulation effects or maturation.

## Repository structure

```
notebooks/
├── exploration/                      # first look at the dataset and the NWB files
├── 05_SO1_stimulation_and_QC.ipynb   # units, stimulation times, artifact mask
├── 06_SO1_prepost_aligned.ipynb      # spike detection and comparison before/after stimulation
└── 07_SO1_spectral_check.ipynb       # power spectra, aperiodic fits, spectral validation
src/neural_mea/so1.py                 # shared functions (reading, QC, peak handling)
data/processed/SO1/                   # stimulation times, artifact mask, analysis windows
results/figures/SO1/                  # figures
```

## How to reproduce

1. Create an environment (Python 3.11) and install the dependencies:

   ```bash
   python3.11 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. Download the SO1 recordings (about 7 GB) from DANDI into `data/raw/SO1/`:

   ```bash
   mkdir -p data/raw && cd data/raw
   dandi download "https://dandiarchive.org/dandiset/001336/draft/files?location=sub-SO1"
   mv sub-SO1 SO1
   ```

3. Run the notebooks in order: 05, 06, 07. The outputs of notebook 05 are already included in `data/processed/SO1/`, so notebooks 06 and 07 can also be run directly.

## References

- Acha et al. (2026). 3D neuromodulation in neural organoids with shell MEAs. *Advanced Healthcare Materials*.
- Wagenaar D. A., Pine J., Potter S. M. (2006). Searching for plasticity in dissociated cortical cultures on multi-electrode arrays. *Journal of Negative Results in BioMedicine*, 5, 16.
- Donoghue T. et al. (2020). Parameterizing neural power spectra into periodic and aperiodic components. *Nature Neuroscience*, 23, 1655–1665.

## Contact

Lorenzo Porcu

https://www.linkedin.com/in/lorenzo-porcu-685436290/
