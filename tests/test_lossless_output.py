from __future__ import annotations

import unittest

import torch

from ncm_lab.data import decode_bytes, encode_completion, encode_prefix
from ncm_lab.model import NCMGenerator, TextVQTokenizer


class LosslessOutputTests(unittest.TestCase):
    def make_tokenizer(self, *, levels: list[int] | None = None) -> TextVQTokenizer:
        lengths = levels or [4, 8, 16]
        return TextVQTokenizer(
            seq_len=lengths[-1],
            levels=lengths,
            latent_dim=8,
            codebook_size=8,
            vocab_size=259,
            decoder_layers=1,
            heads=2,
            lossless_final_level=True,
        )

    def test_final_codes_are_the_original_byte_tokens(self) -> None:
        tokenizer = self.make_tokenizer()
        targets = encode_completion('{"x":1}', tokenizer.seq_len).unsqueeze(0)

        codes = tokenizer.encode_codes(targets)
        decoded = tokenizer.decode_codes(codes)

        self.assertEqual(tokenizer.codebooks[-1].num_embeddings, tokenizer.vocab_size)
        self.assertTrue(torch.equal(codes[-1], targets))
        self.assertTrue(torch.equal(decoded, targets))
        self.assertEqual(decode_bytes(decoded[0].tolist()), '{"x":1}')

    def test_lossless_tokenizer_forward_has_finite_loss(self) -> None:
        tokenizer = self.make_tokenizer()
        targets = encode_completion("OK", tokenizer.seq_len).unsqueeze(0)

        result = tokenizer(targets, cutoff=len(tokenizer.levels))

        self.assertTrue(torch.isfinite(result["loss"]))
        self.assertTrue(torch.equal(result["codes"][-1], targets))

    def test_single_level_lossless_tokenizer_has_zero_vq_loss(self) -> None:
        tokenizer = self.make_tokenizer(levels=[8])
        targets = encode_completion("A", tokenizer.seq_len).unsqueeze(0)

        result = tokenizer(targets, cutoff=1)

        self.assertEqual(result["vq_loss"].item(), 0.0)
        self.assertTrue(torch.equal(result["codes"][-1], targets))

    def test_generator_can_decode_its_predicted_byte_ids_directly(self) -> None:
        tokenizer = self.make_tokenizer()
        generator = NCMGenerator(
            tokenizer,
            prefix_len=32,
            generator_width=16,
            generator_layers=1,
            heads=2,
        )
        prefix = encode_prefix("write a small action", 32).unsqueeze(0)

        codes = generator.generate_codes(prefix, temperature=0.0)
        decoded = tokenizer.decode_codes(codes)

        self.assertEqual(decoded.shape, (1, tokenizer.seq_len))
        self.assertTrue(torch.equal(decoded, codes[-1]))
        self.assertGreaterEqual(decoded.min().item(), 0)
        self.assertLess(decoded.max().item(), tokenizer.vocab_size)

    def test_legacy_mode_keeps_its_original_codebook_sizes(self) -> None:
        tokenizer = TextVQTokenizer(
            seq_len=16,
            levels=[4, 8, 16],
            latent_dim=8,
            codebook_size=8,
            vocab_size=259,
            decoder_layers=1,
            heads=2,
        )

        self.assertFalse(tokenizer.lossless_final_level)
        self.assertEqual(
            [book.num_embeddings for book in tokenizer.codebooks], [8, 8, 8]
        )

    def test_lossless_utf8_decode_rejects_invalid_byte_sequences(self) -> None:
        with self.assertRaises(UnicodeDecodeError):
            decode_bytes([0xFF], errors="strict")
        with self.assertRaises(ValueError):
            decode_bytes([256, 65], errors="strict")

        self.assertEqual(decode_bytes([0xFF]), "\ufffd")


if __name__ == "__main__":
    unittest.main()
