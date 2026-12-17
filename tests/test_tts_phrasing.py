import unittest

from TTS.tts import PauseKind, StreamingTextSplitter, split_tts_language_chunks


def stream(fragments, **options):
    splitter = StreamingTextSplitter(**options)
    results = []
    for fragment in fragments:
        results.extend(splitter.append(fragment))
    return results + splitter.append("", final=True)


class SpeechPhrasingTests(unittest.TestCase):
    def test_android_tags_are_silent_across_token_boundaries(self):
        reply = "[CALM]Take a [calm and chearful]breath. [Happy][Playful]Then try [option A]."
        expected = ["Take a breath.", "Then try option A."]
        for fragments in ([reply], list(reply)):
            self.assertEqual([r.text for r in stream(fragments)], expected)
        self.assertEqual(stream(list("[Calm][Curious]")), [])

    def test_client_segments_keep_tags_and_digits_while_speech_reads_years(self):
        reply = " [Calm] It is 2026.  [Happy] ChatGPT reports 2,026 items at 5.05%. "
        results = stream(list(reply))
        self.assertEqual("".join(r.source_text for r in results), reply)
        self.assertEqual([r.text for r in results], [
            "It is twenty twenty six.", "ChatGPT reports 2,026 items at 5.05%.",
        ])

    def test_short_greeting_and_title_stay_with_sentence(self):
        reply = 'Hi! Dr. Rao said, “Take a breath.” Then we continued.'
        results = stream(list(reply))
        self.assertEqual([r.text for r in results], [
            'Hi! Dr. Rao said, “Take a breath.”', 'Then we continued.',
        ])
        self.assertEqual(results[-1].pause, PauseKind.NONE)

    def test_long_reply_prefers_clause_and_preserves_unfinished_word(self):
        reply = "First take a slow breath, then gently straighten your shoulders and relax."
        expected = ["First take a slow breath,", "then gently straighten your shoulders and relax."]
        for fragments in ([reply], list(reply)):
            results = stream(fragments, max_words=8)
            self.assertEqual([r.text for r in results], expected)
            self.assertEqual(results[0].pause, PauseKind.NONE)

    def test_ordinary_sentence_stays_together_past_twenty_words(self):
        reply = ("When you feel ready, take a slow breath and give yourself a moment "
                 "to think about what you want to say next.")
        self.assertEqual([r.text for r in stream(list(reply))], [reply])

    def test_hindi_boundaries_and_single_english_word(self):
        results = stream(list("धीरे बोलना ठीक है। फिर आगे बढ़ें।"))
        self.assertEqual([r.text for r in results], ["धीरे बोलना ठीक है।", "फिर आगे बढ़ें।"])
        chunks = split_tts_language_chunks("आज हम app खोल कर देखेंगे।")
        self.assertEqual([c.text for c in chunks], ["आज हम app खोल कर देखेंगे।"])
