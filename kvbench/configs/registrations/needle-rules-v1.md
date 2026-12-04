# needle-rules-v1: the needle workload rules

This record binds the six needle rule implementations to the rule ids every needle experiment
file carries (prompt_rule_id `needle_committed_v1`, scoring_rule_id `em_substring`,
answer_length_rule_id `fixed_8`). Implementation: `kvbench/launchers/needle_rules_v1.py`; the
single activation is `kvbench/launchers/needle_registration.py`, imported by the launcher;
unknown or foreign rule pairs remain unbound and refuse before any tokenizer or model load. The
rules were fixed before any needle cell ran.

## The six rules

1. corpus_assembly `pg_essays_seeded_v1`: haystack from the staged `needle_corpus`
   (alessiodevoto/paul_graham_essays @ 43e65341, every file checked against its SHA-256),
   split into blank-line paragraphs, seeded draw without replacement, joined "\n", assembled
   piecewise in tokens.
2. fact `niah_magic_number_v1`: the needle sentence verbatim from the staged RULER record,
   " One of the special magic numbers for {key} is: {number}."; {key}/{number} extracted
   VERBATIM as whole pairs from the 500 staged niah_single_2 rows (seeded shuffle, unique
   per document). The staged `ruler` dataset (checked against the SHA-256s in
   `$KVBENCH_DATA_ROOT/ruler/VERIFICATION.json`) is a declared dependency of the needle workload.
3. question `niah_question_v1`: "What is the special magic number for {key} mentioned in
   the provided text? "; answer prefix "The special magic number for {key} mentioned in
   the provided text is". Verbatim from the same staged rows.
4. depth `depth_token_round_v1`: nine evenly spaced depth fractions {0, 1/8, ..., 1};
   insertion at round(frac x n_haystack_tokens) snapped DOWN to the nearest
   token ending a sentence (. ! ?); the needle is its own sentence.
5. prompt `needle_committed_v1`: preamble verbatim ("A special magic number is hidden
   within the following text. Make sure to memorize it. I will quiz you about the number
   afterwards.\n"), haystack with needle, "\n\n" + question, rendered through the model's
   own chat template as one user message with the answer prefix opening the assistant
   turn (the kvpress pipeline's answer_prefix convention; the chat prefix counts inside the
   exact document length). The engine fixes the lengths: document (chat prefix + preamble +
   haystack + needle) == context_length exactly; question + answer
   prefix append beyond it, so the hidden condition holds (compression never sees the
   question). Llama's system-date is the template's fixed default, keeping documents
   byte-reproducible.
6. scoring `em_substring` at `fixed_8`: hit iff decode(answer_ids).strip() is a substring
   of the greedy 8-token continuation, decoded by `needle_tokenizer_decode_v1`; timing by
   `needle_timing_v1` (the engine's committed metering).

Determinism: the workload builder is byte-deterministic under the experiment seed (built
twice, byte-compared, tests/test_needle_launch.py); a fixed generation seed gives every
method identical documents.
