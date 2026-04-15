# BiGMatch: Linking Biosynthetic Gene Clusters to their Products via Joint Genomic-Spectral-Molecular Embeddings

This repository contains the code and data files necessary to train BiGMatch, as well as the model weights of the final model. BiGMatch enables linking and biosynthetic gene clusters to spectra and molecular structures of the corresponding natural products and vice versa.

![](overview.png)

# Environment configuration

The provided code requires an environment with [PyTorch](https://github.com/pytorch/pytorch), [PyTorch Geometric](https://github.com/pyg-team/pytorch_geometric), [PyTorch Lightning](https://github.com/Lightning-AI/pytorch-lightning), and [RDKit](https://github.com/rdkit/rdkit) installed and configured. A customized version of [asciichartpy](https://pypi.org/project/asciichartpy/) is included with the repository.


# Overview

`train.py` is the training script used to build and evaluate the BiGMatch model. Normally, the script accepts one command line argument representing the data split. If the split is specified as a number between `0` and `9` (inclusive), the script will perform an evaluation run, splitting the dataset into ten folds and using the fold corresponding to the argument as the test set. This mode permits evaluating the model performance using cross-validation. Alternatively, the data split can be set to `200`, which performs no evaluation and exports the trained model.

The training script also accepts a second optional argument specifying a model configuration string, for example `Pfam2Vec_Graph_DreaMS_NPair`. This capability is used to evaluate different model configurations in bulk. The performance metrics from the different runs are saved as JSON files in the `results` directory. For more details on the format of the configuration string and supported features, please see the source code.

The resulting trained model is included with the repository as the PyTorch Lightning checkpoint file `model.ckpt`.

# Inputs

The data files are included with this repository in compressed form as `data.7z.001` and `data.7z.002`. The archive should be extracted into the `data` directory prior to training the model.

Spectra information is provided as `spectra.json`, with spectra embeddings in `spectra-embed.json` or `spectra-binned.json` for DreaMS and binned spectra representations, respectively. The main `spectra.json` file contains a `smiles` list of SMILES strings of natural products and the `tracking` dictionary, mapping a spectrum index to a tuple of SMILES index and collision energy. The embeddings files contain a list of spectra embeddings ordered by spectra indices in the main file.

BGC embeddings are provided in several ways depending on the representation type. For Pfam2Vec embeddings, the script expects the `pfam2vec_bgc_data.tsv` file containing a tab-delimited CSV table with BGC identifiers in the `identifier` column and a Pfam2Vec embedding, as a JSON format list, in the `features` column. For ESM Cambrian (ESM C) embeddings, the script reads the `features-mibig-average.json` file containing a JSON dictionary, with BGC identifiers as keys and ESM C embedding vectors as values. Finally, for BiGCARP embeddings, the script expects the `mibig_embeddings.pkl` file containing a Pandas DataFrame, with BGC identifiers in the `mibig_id` column and BiGCARP embeddings in the `features` column.

MoLFormer and ChemBERTa embeddings for natural products are provided as JSON files named `molformer-embeds.json` or `chemberta-embeds.json`, respectively, each containing a dictionary linking SMILES strings to embedding vectors.

Finally, a list of BGCs and their natural products is provided as a JSON file named `bgcs-mibig.json`. This file contains a dictionary with BGC identifiers as keys and the corresponding compound SMILES as values. The training script will retrieve the necessary BGC, spectra, and molecule representations from the above-mentioned embedding files.

# License

The code in this project is offered under the MIT license. See the `LICENSE.md` file for details.
