# AI-generated image detection and Transformer image captioning

This repository contains two computer vision experiments. The first explores
whether a CNN can distinguish AI-generated images from human-created images.
The second uses a Transformer to generate natural-language captions for images.

| Notebook | Dataset | Task |
| --- | --- | --- |
| [AI_vs_human_data_EDA.ipynb](AI_vs_human_data_EDA.ipynb) | [AI vs. Human Generated Dataset](https://www.kaggle.com/datasets/alessandrasala79/ai-vs-human-generated-dataset) | Exploratory data analysis and binary classification |
| [AI_vs_human_images.ipynb](AI_vs_human_images.ipynb) | AI vs. Human Generated Dataset | PyTorch CNN with train, validation, and test splits |
| [AI_vs_human_images_80_20.ipynb](AI_vs_human_images_80_20.ipynb) | AI vs. Human Generated Dataset | Earlier PyTorch CNN experiment with an 80/20 split |
| [ViT.ipynb](ViT.ipynb) | AI vs. Human Generated Dataset | Pretrained Vision Transformer fine-tuning |
| [Transformer.ipynb](Transformer.ipynb) | [Flickr8k](https://www.kaggle.com/datasets/adityajn105/flickr8k) | Image captioning |

## AI-generated image detection

The notebook loads the dataset with KaggleHub, inspects the class distribution,
displays examples from both classes, and explores RGB pixel distributions,
channel counts, image dimensions, aspect ratios, and brightness. The labels are
`0` for human-created images and `1` for AI-generated images.

The baseline CNN uses three convolution and max-pooling stages followed by a
dense layer, dropout, and a two-class softmax. The experiment resizes the first
500 labeled images to 128 × 128 RGB, scales pixels to [0, 1], and splits the
subset into 400 training and 100 validation images. Training uses rotation,
translation, shear, zoom, and horizontal flips.

The original five-epoch run reached **77% validation accuracy at epoch 4**
and **75% at epoch 5**. These numbers describe the 100-image validation split.
This notebook contains one Keras CNN baseline. The PyTorch and ViT experiments are described below.

To run it, open the notebook in Jupyter or Colab with KaggleHub, NumPy, pandas,
Matplotlib, Seaborn, Pillow, PyTorch, torchvision, TensorFlow/Keras, and
scikit-learn installed. Run the cells in order. Check that the CSV loading cell
selects the correct train and test filenames for the downloaded dataset version.
The image-statistics loop reads the full training set and can take time.

## PyTorch CNN experiments

The main PyTorch CNN notebook uses a 10,000-image subset and separates
training, validation, and testing. Its saved classification report showed
**85% accuracy** on 1,500 held-out images, with **71% recall** for AI-generated
images and **99% recall** for human-created images.

The 80/20 variant evaluates the same 20% split after each epoch. Its saved
scores serve as validation results. Both notebooks expect
`/content/Grayscale_indexes.csv` to contain row indices for grayscale images.
The CSV is not bundled. The notebooks use a Colab GPU environment and load
the RAPIDS cuML acceleration extension.

## Vision Transformer detection experiment

`ViT.ipynb` loads an ImageNet-pretrained torchvision ViT-B/16, replaces
its classification head with a two-class layer, and defines a five-epoch
fine-tuning loop on 224 × 224 RGB images. The original saved outputs showed
that the weights downloaded. A completed training or evaluation result was
not recorded. Evaluation is commented out, and the Kaggle test CSV has
no labels for the test loader to read.

For a direct CNN and ViT comparison, use the same labeled holdout for
both models and apply the preprocessing specified by the pretrained ViT weights.

## Transformer image captioning

The notebook resizes Flickr8k images to 299 × 299 and extracts an 8 × 8 grid
of 2,048-dimensional features with ImageNet-pretrained InceptionV3. It caches
the feature arrays as NumPy files. The encoder projects the 64 spatial tokens
to 512 dimensions and adds 2D sinusoidal positional encoding. A four-layer,
eight-head Transformer encoder and decoder learn to predict caption tokens.
Inference uses greedy decoding from the start token to the end token.

Open the notebook in Colab with a GPU runtime. Follow the Kaggle setup cells
to download Flickr8k, then run preprocessing, feature extraction, and training.
Use your own Kaggle credentials and keep them outside version control.
Set the save and load checkpoint paths to a writable directory. The original
notebook uses older TensorFlow/Keras APIs, so imports, model calls, or checkpoint
code may need updates on a current runtime. The final cells also include a
standalone OpenCV/SciPy keyframe extraction function.

The saved caption evaluation illustrated single-image BLEU. For a benchmark,
split by image filename before fitting the tokenizer, mask padding in token
accuracy, and compute corpus BLEU using all references for each held-out image.

The notebooks are distributed with cell outputs cleared. Datasets,
credentials, cached features, and checkpoints are obtained or generated
locally when running the notebooks.
