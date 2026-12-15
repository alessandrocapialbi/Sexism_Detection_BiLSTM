# Sexism Intention Detection: BiLSTMs vs. Fine-Tuned Transformers (EXIST 2023 Task 2)

Assignment 1 of the Natural Language Processing course (University of Bologna, A.Y. 2025-2026).
The project classifies the **intention** behind sexist tweets, following EXIST 2023 Task 2, and compares
recurrent models on GloVe embeddings with fine-tuned pretrained Transformers.

All code, outputs, figures and comments are in the notebook [`LSTM.ipynb`](LSTM.ipynb), committed with its outputs.

## Task

Each English tweet is assigned one of four labels:

| Label | Meaning |
|---|---|
| `-` (non-sexist) | no sexist content |
| `DIRECT` | the tweet itself is sexist or promotes sexist behaviour |
| `REPORTED` | the tweet reports a sexist event or statement |
| `JUDGEMENTAL` | the tweet describes a sexist situation in order to criticise it |

Every tweet has six annotators. The label is the majority vote, and tweets without a clear majority are removed.
The classes are strongly imbalanced: most tweets are non-sexist. The validation set has 150 tweets and the test set 280.

## Approach

### 1. Data preparation

- Only English tweets are kept, with the fields `id_EXIST`, `lang`, `tweet` and the aggregated label.
- Cleaning: emojis, hashtags, mentions, URLs and special characters are removed; quotation marks are normalised;
  the text is lemmatised with NLTK.
- **Class imbalance:** the training set is balanced by random upsampling of the minority classes. The Transformer is
  trained both without and with upsampling, to measure its effect.

### 2. BiLSTM models on GloVe

- Vocabulary built with a Keras `TextVectorization` layer fitted on the training set only; unseen words map to `<UNK>`.
- Embedding matrix from pretrained Twitter GloVe vectors; words missing from GloVe get a random vector.
- Two architectures:
  - **Base:** embedding, one bidirectional LSTM layer, softmax classifier (GloVe 50d).
  - **Stacked:** embedding, two bidirectional LSTM layers, softmax classifier (GloVe 100d).
- **Hyperparameter search with Optuna** (60 trials per architecture, median pruner). Each trial is scored by the
  macro F1 averaged over 3 seeds, so that the search does not select parameters that only work for one initialisation.
- Final training with the best parameters on **5 seeds**, with early stopping, learning-rate reduction on plateau and
  gradient clipping (the stacked model suffers from exploding gradients).

### 3. Fine-tuned Transformers

- [`cardiffnlp/twitter-roberta-base-hate`](https://huggingface.co/cardiffnlp/twitter-roberta-base-hate) loaded from
  Hugging Face with a new 4-class classification head, fine-tuned with the `Trainer` API: learning rate 5e-5, up to 10
  epochs, early stopping, best checkpoint selected by validation macro F1, **3 seeds**.
- The same pipeline is run without and with upsampling of the training set.

### 4. Extensions

- **Domain-specific model:** [`NLP-LTU/bertweet-large-sexism-detector`](https://huggingface.co/NLP-LTU/bertweet-large-sexism-detector),
  a larger model already trained for sexism detection on tweets, fine-tuned with a lower learning rate (1e-5).
- **Hierarchical pipeline:** a binary classifier first decides whether the tweet is sexist; a second classifier then
  assigns one of the three intentions only to the tweets flagged as sexist. The idea is to stop the majority class
  from dominating the intention decision.

### 5. Error analysis

Run on every model:

- descriptive statistics: normalised error distribution per true class, confidence distribution, prediction entropy,
  tweet length, top keywords and bigrams of the three most frequent error types;
- a **logistic regression** of correctness on word count, average word length, prediction entropy and
  out-of-vocabulary count, to see which factors have a statistically significant effect;
- a **SHAP** analysis of the most confident wrong prediction and of the least confident correct prediction.

## Results

Macro-averaged metrics, mean ± standard deviation over the seeds.

| Model | Seeds | Validation F1 | Test F1 | Test precision | Test recall |
|---|---|---|---|---|---|
| Base BiLSTM (GloVe 50d) | 5 | 0.344 ± 0.058 | 0.358 ± 0.050 | 0.373 ± 0.032 | 0.395 ± 0.030 |
| Stacked BiLSTM (GloVe 100d) | 5 | 0.406 ± 0.045 | 0.393 ± 0.043 | 0.407 ± 0.035 | 0.414 ± 0.030 |
| Twitter-RoBERTa-hate, no upsampling | 3 | 0.531 ± 0.024 | 0.464 ± 0.007 | 0.459 ± 0.022 | 0.486 ± 0.040 |
| Twitter-RoBERTa-hate, upsampling | 3 | 0.520 ± 0.013 | 0.522 ± 0.012 | 0.508 ± 0.012 | 0.578 ± 0.017 |
| BERTweet-large sexism detector | 3 | 0.588 ± 0.025 | **0.551 ± 0.020** | 0.588 ± 0.009 | 0.533 ± 0.027 |

The hierarchical pipeline was evaluated once, with the best binary and intention checkpoints: macro F1 of 0.55 on
both the validation and the test set (test accuracy 0.74).

What the results show:

- **Transformers are clearly ahead of the BiLSTMs.** The recurrent models separate sexist from non-sexist tweets to
  some extent, but cannot tell the three intentions apart and tend to predict the majority class.
- **Upsampling reduces overfitting.** Without it, RoBERTa loses about 7 points of macro F1 from validation to test;
  with it, validation and test scores match and the test F1 rises from 0.464 to 0.522.
- **The domain-specific BERTweet model is the best single model** (test macro F1 0.551), with higher precision and
  lower recall than RoBERTa: it tends to send uncertain sexist tweets to the non-sexist class.
- **The hardest distinction is `JUDGEMENTAL` against `REPORTED`**, two classes with very similar content. Many of the
  high-confidence errors are tweets that are borderline also for a human reader.
- **Prediction entropy is the only factor that consistently explains the errors** of the Transformers in the logistic
  regression: when the model is confident, it is almost always right.
- The stacked BiLSTM is very sensitive to initialisation. It looked better during tuning on a single seed and was then
  beaten by the base model over several seeds, which is why the search averages over 3 seeds.

The comments under each cell of the notebook discuss the individual models, with examples of misclassified tweets.

## Limitations

- The dataset is small (150 validation and 280 test tweets), so differences of a few points between models are within
  the variation across seeds.
- The best checkpoint is selected on the validation set, so validation scores are optimistic.
- The hierarchical pipeline was evaluated with a single pair of checkpoints, not over several seeds.
- Random upsampling only repeats existing tweets. A class-weighted loss or real data augmentation were not tried.

## Reproducing

The notebook was written for Google Colab with a GPU.

1. Open [`LSTM.ipynb`](LSTM.ipynb) in Colab or Jupyter.
2. The first cells clone the course material, which contains the dataset
   ([nlp-unibo/nlp-course-material](https://github.com/nlp-unibo/nlp-course-material), `2025-2026/Assignment 1`), and
   install the dependencies.
3. The Twitter GloVe vectors (`glove.twitter.27B.50d.txt` and `glove.twitter.27B.100d.txt`) must be available: on
   Colab the notebook reads them from Google Drive, otherwise it downloads them.
4. Run the cells in order. The Optuna search and the multi-seed training take most of the time.

The error-analysis section loads the trained models from local paths. The weights are not in the repository, so that
section needs the models produced by the training cells of the same run.

Main libraries: TensorFlow/Keras (BiLSTMs), Hugging Face `transformers`, `datasets` and `evaluate` (Transformers),
Optuna, Gensim, NLTK, SHAP, statsmodels, scikit-learn.

## Authors

Group project by:

- [Alessandro Capialbi](https://github.com/capialbino)
- [Ludovico Gorrieri](https://github.com/LuGorr)
- [Giacomo Antonelli](https://github.com/IGieckI)
- [Faezeh Sarlakifar](https://github.com/faezesarlakifar)

## Credits

Natural Language Processing course, University of Bologna. Professor: Paolo Torroni. Teaching assistants:
Federico Ruggeri and Eleonora Mancini.

The task and the data come from [EXIST 2023](http://nlp.uned.es/exist2023/) (sEXism Identification in Social neTworks).
This project was developed for academic and educational purposes.
