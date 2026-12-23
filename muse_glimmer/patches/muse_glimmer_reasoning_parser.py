# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Compatibility entry point for the Muse Glimmer reasoning parser."""

from vllm.reasoning.muse_reasoning_parser import MuseReasoningParser


class MuseGlimmerReasoningParser(MuseReasoningParser):
    _glimmer_compat = True

    def count_reasoning_tokens(self, token_ids):
        """Count only to=self bodies in a completion, including an open tail.

        The v0.34 compatibility class delegates to the single-start-token
        counter. Muse has a variable-width recipient header, so that counter
        always returns zero even when the response has a reasoning field.
        """
        if self._marker_ids is None:
            vocab = self.vocab
            boundaries = {
                vocab[m] for m in ("<|eom|>", "<|eot|>", "<|start|>") if m in vocab
            }
            self._marker_ids = (vocab.get("<|message|>"), boundaries)
        message, boundaries = self._marker_ids
        start = count = 0
        active = False
        for i, token in enumerate(token_ids):
            if token == message:
                header = self.model_tokenizer.decode(list(token_ids[start:i]))
                active = header.strip().split()[-1:] == ["to=self"]
                start = i + 1
            elif token in boundaries:
                active = False
                start = i + 1
            elif active:
                count += 1
        return count
