import os
import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from hashlib import sha256

import numpy as np
from ml_case_studies.text import (
    PAD, UNK, binary_presence, binary_vectorizer, fit_text_models, fit_vocabulary,
    encode_tokens, hash_bucket, hashed_tokens, history_series, load_text_split,
    local_embedding_matrix, load_local_pretrained_vectors, one_hot, plot_histories,
    score_predictions, tokenize, fit_recurrent_models,
)


class TextTests(unittest.TestCase):
    def test_binary_presence_first_repeated_and_order(self):
        actual = binary_presence([[2, 2, 3], [1]], 5)
        np.testing.assert_array_equal(actual, [[0, 0, 1, 1, 0], [0, 1, 0, 0, 0]])
        vec = binary_vectorizer()
        x = vec.fit_transform([["dog", "dog", "cat"], ["cat"]]).toarray()
        np.testing.assert_array_equal(x, [[1, 1], [1, 0]])

    def test_vocabulary_fitted_only_training_and_unk_padding(self):
        vocab = fit_vocabulary([["cat", "dog"], ["dog"]])
        self.assertEqual(vocab, {"dog": 2, "cat": 3})
        ids = encode_tokens([["dog", "otter", "dog"]], vocab, 4)
        np.testing.assert_array_equal(ids, [[2, UNK, 2, PAD]])
        encoded = one_hot(ids, 4)
        self.assertEqual(encoded.shape, (1, 4, 4))
        self.assertEqual(encoded[0, 1, UNK], 1)
        self.assertEqual(encoded[0, 3].sum(), 0)
        np.testing.assert_array_equal(encode_tokens([["cat", "dog"]], vocab, 1), [[3]])

    def test_character_map_and_unicode(self):
        vocab = fit_vocabulary([list("cat")])
        self.assertIn("c", vocab)
        self.assertEqual(encode_tokens([list("cĀ")], vocab, 3)[0, 1], UNK)
        self.assertEqual(tokenize("Dogs, CATS!"), ["dogs", "cats"])

    def test_stable_hash_and_current_token(self):
        expected = hash_bucket("dogs", 97)
        env = dict(os.environ, PYTHONHASHSEED="317")
        output = subprocess.check_output(
            [sys.executable, "-c", "from ml_case_studies.text import hash_bucket; print(hash_bucket('dogs', 97))"],
            text=True, env=env,
        )
        self.assertEqual(int(output), expected)
        tokens = [["dogs", "cats", "dogs"]]
        values = hashed_tokens(tokens, 97, 4)
        self.assertEqual(values[0, 1, hash_bucket("cats", 97)], 1)
        self.assertEqual(values[0, 3].sum(), 0)

    def test_fixture_splits_label_map_and_train_only_preprocessing(self):
        for task in ("imdb", "reuters"):
            split = load_text_split(task, mode="synthetic")
            same = load_text_split(task, mode="synthetic")
            self.assertEqual(split.summary(), same.summary())
            self.assertFalse(set(split.train_ids) & set(split.validation_ids))
            self.assertFalse(set(split.train_ids) & set(split.test_ids))
            self.assertFalse(set(split.validation_ids) & set(split.test_ids))
            results, pipelines = fit_text_models(split, mlp_epochs=2)
            for pipeline in pipelines.values():
                fitted_vocabulary = pipeline.named_steps["features"].vocabulary_
                self.assertFalse(any(token.startswith("test") for token in fitted_vocabulary))
            for rec in results.values():
                self.assertEqual(rec["held_out"]["n"], len(split.y_test))
                self.assertEqual(np.array(rec["held_out"]["confusion_matrix"]).sum(), len(split.y_test))
                self.assertEqual(sorted(map(int, rec["held_out"]["support"])), split.classes)

    def test_optional_corpus_requires_opt_in(self):
        with patch.dict(os.environ, {"ML_CASE_STUDIES_DATA_APPROVED": "0"}):
            with self.assertRaisesRegex(ValueError, "Review dataset"):
                load_text_split("imdb", mode="keras")

    def test_metric_alignment(self):
        with self.assertRaises(ValueError):
            score_predictions([0, 1], [0], [0, 1], ["a", "b"])

    def test_histories_use_distinct_values(self):
        first = {"accuracy": [.1, .2], "val_accuracy": [.3, .4],
                 "loss": [1.2, 1.1], "val_loss": [2.4, 2.2]}
        second = {"accuracy": [.4, .5], "val_accuracy": [.6, .7],
                  "loss": [1.8, 1.7], "val_loss": [2.9, 2.7]}
        np.testing.assert_array_equal(history_series(first)["val_loss"], first["val_loss"])
        fig, axes = plot_histories({"SimpleRNN": first, "LSTM": second})
        np.testing.assert_array_equal(axes[0, 1].lines[1].get_ydata(), first["val_loss"])
        np.testing.assert_array_equal(axes[1, 1].lines[1].get_ydata(), second["val_loss"])
        import matplotlib.pyplot as plt
        plt.close(fig)
        with self.assertRaises(ValueError):
            history_series({key: vals for key, vals in first.items() if key != "val_loss"})

    def test_embeddings_and_local_provenance(self):
        vocab = fit_vocabulary([["cat", "dog"]])
        a = local_embedding_matrix(vocab, 4)
        b = local_embedding_matrix(vocab, 4)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(a.shape, (4, 4))
        np.testing.assert_array_equal(a[PAD], np.zeros(4))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "toy.txt"
            path.write_text("cat 1 2\nother 3 4\n", encoding="utf-8")
            digest = sha256(path.read_bytes()).hexdigest()
            vectors, coverage = load_local_pretrained_vectors(path, vocab, 2, digest)
            self.assertEqual(coverage["matched"], 1)
            self.assertEqual(coverage["coverage"], .5)
            np.testing.assert_array_equal(vectors[vocab["cat"]], [1, 2])
            np.testing.assert_array_equal(vectors[vocab["dog"]], [0, 0])
            self.assertEqual(coverage["sha256"], digest)
            with self.assertRaises(ValueError):
                load_local_pretrained_vectors(path, vocab, 2, "0" * 64)


@unittest.skipUnless(
    all(importlib.util.find_spec(m) is not None for m in ("keras", "tensorflow")),
    "optional neural environment not installed",
)
class RecurrentSmokeTests(unittest.TestCase):
    def test_real_tiny_training_and_heldout_report(self):
        split = load_text_split("imdb", mode="synthetic")
        results, histories = fit_recurrent_models(split, epochs=1, max_length=8)
        self.assertEqual(set(results), {"SimpleRNN", "LSTM"})
        for name, run in results.items():
            self.assertEqual(run["held_out"]["n"], len(split.test_ids))
            self.assertEqual(run["selected_epoch"], 1)
            self.assertTrue(np.isfinite(history_series(histories[name])["val_loss"]).all())
            self.assertGreater(run["parameter_count"], 0)


if __name__ == "__main__":
    unittest.main()
