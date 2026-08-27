import math

from coherex.quality import merge_subtitles, segment_subtitles


def format_timestamp(seconds: float, is_vtt: bool = False):
    if seconds < 0:
        raise ValueError("timestamp must be non-negative")
    milliseconds = round(seconds * 1000.0)
    hours, milliseconds = divmod(milliseconds, 3_600_000)
    minutes, milliseconds = divmod(milliseconds, 60_000)
    whole_seconds, milliseconds = divmod(milliseconds, 1_000)
    separator = "." if is_vtt else ","
    return f"{hours:02d}:{minutes:02d}:{whole_seconds:02d}{separator}{milliseconds:03d}"


class SubtitlesProcessor:
    def __init__(self, segments, lang, max_line_length=45, min_char_length_splitter=30, is_vtt=False):
        self.segments = segments
        self.lang = lang
        self.max_line_length = 30 if lang in {"zh", "ja"} else max_line_length
        self.min_char_length_splitter = 20 if lang in {"zh", "ja"} else min_char_length_splitter
        self.is_vtt = is_vtt

    def process_segments(self, advanced_splitting=True):
        subtitles = []
        for segment in self.segments:
            if advanced_splitting:
                subtitles.extend(segment_subtitles(
                    segment,
                    self.lang,
                    self.max_line_length,
                    self.min_char_length_splitter,
                ))
            elif segment.get("text", "").strip():
                subtitles.append({
                    "start": segment["start"],
                    "end": segment["end"],
                    "text": segment["text"].strip(),
                })
        return merge_subtitles(subtitles, self.lang, self.max_line_length)

    def save(self, filename="subtitles.srt", advanced_splitting=True):
        subtitles = self.process_segments(advanced_splitting)
        with open(filename, "w", encoding="utf-8") as file:
            if self.is_vtt:
                file.write("WEBVTT\n\n")
            for index, subtitle in enumerate(subtitles, 1):
                start = format_timestamp(subtitle["start"], self.is_vtt)
                end = format_timestamp(subtitle["end"], self.is_vtt)
                file.write(f"{index}\n{start} --> {end}\n{subtitle['text'].strip()}\n\n")
        return len(subtitles)