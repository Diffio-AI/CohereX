from coherex.quality import clean_hallucination_text, merge_subtitles, repair_word_timestamps, segment_subtitles


def test_clean_hallucination_text_removes_repeated_tail():
	assert clean_hallucination_text("hello world hello world hello world") == ""


def test_clean_hallucination_text_keeps_valid_prefix():
	assert clean_hallucination_text("valid sentence token token token") == "valid sentence"


def test_clean_hallucination_text_preserves_legitimate_line():
	assert clean_hallucination_text("Same line") == "Same line"


def test_split_segment_prefers_sentence_punctuation():
	subtitles = segment_subtitles(
		{"start": 0.0, "end": 4.0, "text": "This is a sentence. This is another sentence."},
		"en",
		max_chars=45,
		min_chars=5,
	)
	assert [subtitle["text"] for subtitle in subtitles] == [
		"This is a sentence.",
		"This is another sentence.",
	]


def test_repair_word_timestamps_distributes_zero_duration_words():
	words = [
		{"word": "One", "start": 0.0, "end": 0.0},
		{"word": "two", "start": 0.0, "end": 0.0},
		{"word": "three", "start": 0.0, "end": 0.0},
	]
	repair_word_timestamps(words, 10.0, 13.0)
	assert all(word["end"] > word["start"] for word in words)
	assert words[0]["start"] == 10.0
	assert words[-1]["end"] == 13.0
	assert all(left["end"] <= right["start"] for left, right in zip(words, words[1:]))


def test_subtitles_merge_adjacent_short_fragments():
	subtitles = merge_subtitles(
		[
			{"start": 1.0, "end": 1.2, "text": "I"},
			{"start": 1.3, "end": 2.0, "text": "agree"},
		], "en", 45
	)
	assert subtitles == [{"start": 1.0, "end": 2.0, "text": "I agree"}]
