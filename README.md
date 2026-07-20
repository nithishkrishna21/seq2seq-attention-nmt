# Neural Machine Translation with Attention (Seq2Seq, LSTM from Scratch)

An attention-based sequence-to-sequence model for French-to-English translation. The LSTM
cell and the attention mechanism are both implemented from the underlying equations, not
via `nn.LSTM` or a library attention layer.

- **Encoder**: a custom LSTM (forget/input/output/cell gates implemented directly) that
  processes the source sentence and produces a hidden state per time step.
- **Attention**: dot-product attention over all encoder hidden states at each decoder step,
  softmax-normalized into attention weights, combined into a context vector.
- **Decoder**: a second custom LSTM that consumes the context vector alongside its own
  hidden state to predict the next word.
- Training uses BLEU on held-out sentences, and attention weights are visualized as
  heatmaps (input words vs. output words) for four sample sentences.

Two implementations live here: `seq2seq.py` (`EncoderRNN`/`AttnDecoderRNN`/`CustomLSTM`) is
the main one; `seq2seq_ref.py` (`SeqEncoder`/`AttnSeqDecoder`/`SimpleLSTM`) is an alternate
implementation of the same architecture.

## Notes on attention behavior

The model produced accurate translations, but the attention heatmaps showed an unexpected
pattern: weights clustered near zero for most positions, with one row dominating near one,
rather than smoothly aligning source and target words. Accurate output despite this suggests
the model was still leveraging useful signal from the dominant token, but the attention
distribution itself wasn't cleanly interpretable, worth digging into further (e.g. checkpoint
selection, training length) if revisited.

## Running

Requires Python 3.6, PyTorch, NLTK, and matplotlib.

```bash
python seq2seq.py --train_file data/fren.train.bpe --dev_file data/fren.dev.bpe --test_file data/fren.test.bpe
```

Checkpoints are written periodically during training (`state_<iters>.pt`); translations are
written to `translations` and attention heatmaps to `heatmap_<n>.png`.

## Data

`data/` contains BPE-tokenized French-English sentence pairs (`fren.train.bpe`,
`fren.dev.bpe`, `fren.test.bpe`), one sentence pair per line, source and target separated by
`|||`.