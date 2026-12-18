# CSCI 580 · Group 4 final project

Nathan Bryant, Elijah Coleman, and Alex Liu

[Final report](FinalReport.pdf) · [Test output](final-run/evaluation/raw-output.txt)

## Original notebook

[Classifier.ipynb](Classifier.ipynb) contains the presentation run and saved outputs. Run the cells in order in Google Colab to repeat that experiment. It downloads MNIST and reads the [class digit collection](https://github.com/boshen-csuchico/Handwritten-Digits-Fall-2026). The local snapshot in `digits/` has 300 images, including a nested folder.

## Final model

Open a terminal in `FinalProject/`. The scoring run used Python 3.13, CPU PyTorch 2.15.0, torchvision 0.29.2, Pillow 13 and NumPy 2.5.4.

1. In Jupyter, open `Classifier.ipynb` from this folder and run the first two code cells to download MNIST into `data/mnist/`. The notebook also imports matplotlib, IPython, pandas and scikit-learn.
2. Run `python experiments/check.py mix` to score `experiments/mix/weights.pt`. It reads the notebook’s preprocessing cells and writes results alongside the checkpoint. The expected counts are 5,928 of 6,000 validation images, 9,898 of 10,000 MNIST test images and 241 of 300 class images.
3. To retrain, copy just the Python files from `experiments/` to a new folder called `rerun/` beside it. Run `python rerun/priors.py 2` then `python rerun/check.py mix`. Training creates a fresh `mix/` folder and stops if it already exists.

[Model notes](final-run/Model%20notes.txt) describe the exported model and its input format. The original notebook uses a smaller network. [Training trials](final-run/comparison.csv) and [earlier runs](earlier-runs/) preserve the experiment records. [Presentation slides](MNIST_Presentation.pdf) show the original run.
