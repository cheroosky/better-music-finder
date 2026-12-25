import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from better_music_finder import find, window
from better_music_finder import words
from better_music_finder.audio import RATE, AudioError, Clip, change, load, load_clip, off_tune, to_wav
from better_music_finder.compare import compare, picture
from better_music_finder.find import Finder, describe, plain_title
from better_music_finder.guesses import ranked_edits
from better_music_finder.history import History
from better_music_finder.shazam import Heard, LookupFailed, Shazam, parse
from better_music_finder.sources import _names_from_player, is_link, names_from
from better_music_finder.store import Recording, Song
from better_music_finder.tone import effects, goes_round, tone


def tune(seed, seconds=24):
    """A made-up melody with chords, in standard tuning."""
    random = np.random.default_rng(seed)
    out = np.zeros(int(seconds * RATE), np.float32)
    at = 0.0
    while at < seconds - 1:
        length = random.choice([0.2, 0.3, 0.45, 0.7])
        t = np.arange(int(length * RATE)) / RATE
        for note in random.integers(48, 84, 3):
            pitch = 440 * 2 ** ((note - 69) / 12)
            sound = sum(np.sin(2 * np.pi * pitch * k * t) / k for k in (1, 2, 3)) * np.exp(-3 * t)
            begin = int(at * RATE)
            out[begin:begin + len(t)] += 0.1 * sound.astype(np.float32)
        at += length
    return out


@pytest.fixture(scope="module")
def songs():
    return {name: tune(seed) for seed, name in enumerate(["right", "wrong", "other"])}


class FakeShazam:
    def __init__(self, *answers):
        self.answers, self.count, self.sent = list(answers), 0, []

    def ask(self, wav):
        self.sent.append(wav)
        self.count += 1
        answer = self.answers.pop(0) if self.answers else None
        if isinstance(answer, Exception):
            raise answer
        return answer


class FakeWords:
    """Knows the words of one song, and "hears" them when told to."""

    def __init__(self, title="", on=False):
        self.title, self.on, self.reads = title, on, 0

    def available(self):
        return self.on

    def search(self, name):
        return [words.Lyrics(self.title, "Writer", "")] if self.title in name else []

    def read(self, samples, say):
        self.reads += 1
        return ["la"]

    def match(self, heard, songs):
        return songs[0]


class Plain(Finder):
    """Takes bare samples, which most tests have."""

    def find(self, clip, names=()):
        return super().find(clip if isinstance(clip, Clip) else Clip(clip), names)


def finder(songs, *answers, listed=(), history=None, sung=None):
    return Plain(FakeShazam(*answers), search=lambda words: list(listed), search_more=(),
                 preview=lambda name: Recording(picture(songs[name]), tone(songs[name]))
                 if name in songs else None, history=history, words=sung or FakeWords())


@pytest.mark.parametrize("pitch,tempo", [(1.25, 1.25), (0.8, 0.8), (1.0, 1.2), (0.841, 1.0), (1.26, 0.85)])
def test_compare_finds_the_edit_and_rejects_other_songs(songs, pitch, tempo):
    clip = picture(change(songs["right"][4 * RATE:20 * RATE], pitch, tempo))
    like = compare(clip, picture(songs["right"]))
    assert like.score > find.SAME_RECORDING
    assert like.speed == pytest.approx(tempo, abs=0.015)
    assert like.semitones == pytest.approx(12 * np.log2(pitch), abs=0.4)
    assert compare(clip, picture(songs["wrong"])).score < find.SAME_RECORDING


@pytest.mark.parametrize("speed", [1, 1.1, 1.25, 0.85])
def test_off_tune(songs, speed):
    offset, clear = off_tune(change(songs["right"], speed, speed))
    expected = (12 * np.log2(speed) + 0.5) % 1 - 0.5
    assert abs((offset - expected + 0.5) % 1 - 0.5) < 0.06 and clear > 0.2


@pytest.mark.parametrize("speed", [1.1, 1.15, 1.2, 1.25, 1.3, 0.9, 0.85, 0.8])
def test_common_speeds_are_guessed_in_the_first_two_lookups(speed):
    offset = (12 * np.log2(speed) + 0.5) % 1 - 0.5
    assert any(abs(e.tempo / speed - 1) < 0.02 and e.tempo == e.pitch for e in ranked_edits(offset)[:8])


@pytest.mark.parametrize("semitones,tempo", [(4, 0.85), (-3, 1.12), (2, 0.9), (-4, 1.18), (0, 1.2), (3, 1), (-5, 1)])
def test_separate_changes_are_guessed_before_the_lookups_run_out(semitones, tempo):
    guessed = ranked_edits(0.0)[:40]
    assert any(abs(e.tempo / tempo - 1) < 0.045 and abs(12 * np.log2(e.pitch) - semitones) < 0.5
               for e in guessed)


def test_silence_has_no_tuning():
    assert off_tune(np.zeros(RATE * 3, np.float32)) == (0.0, 0.0)


@pytest.mark.parametrize("given,plain", [
    ("bad romance (Sped up)", "bad romance"), ("Song (Slowed + Reverb)", "Song"),
    ("Song - Nightcore", "Song"), ("Song (Super Slowed)", "Song"),
    ("Running Up That Hill (2018 Remaster)", "Running Up That Hill (2018 Remaster)"),
    ("Speed", "Speed"), ("Reverbia", "Reverbia")])
def test_plain_title(given, plain):
    assert plain_title(given) == plain


def test_wrong_answer_is_not_trusted(songs):
    clip = change(songs["right"][:16 * RATE], 1.25, 1.25)
    result = finder(songs, Heard("Wrong", "A", "", "wrong", 0.016),
                    Heard("Right", "B", "", "right", 0.001)).find(clip)
    assert (result.title, result.certainty, result.lookups) == ("Right", "confirmed", 2)
    assert result.speed == pytest.approx(1.25, abs=0.015)
    assert result.maybe == ["Wrong by A"]


def test_edited_release_leads_to_the_original(songs):
    clip = change(songs["right"][:16 * RATE], 1.25, 1.25)
    result = finder(songs, Heard("Right (Sped Up)", "X", "", "", 0.0),
                    listed=[Song("Other", "C", "other"), Song("Right", "B", "right")]).find(clip)
    assert (result.title, result.artist, result.heard_as) == ("Right", "B", "Right (Sped Up)")


def test_remix_leads_to_the_original(songs):
    search = finder(songs, Heard("Right (House Remix)", "X", "", "", 0.02))
    search.search = lambda words: [Song("Right", "B", "right")] if words == "Right" else []
    result = search.find(songs["right"][:14 * RATE])
    assert (result.artist, result.certainty, result.lookups) == ("B", "confirmed", 1)
    assert find.bare_title("Resonance - Johnny Silverhand") == "Resonance"
    assert find.bare_title("(I Can't Get No) Satisfaction") == "(I Can't Get No) Satisfaction"


def test_second_source_is_used_when_the_first_has_nothing(songs):
    search = finder(songs, listed=[Song("Wrong", "A", "wrong")])
    asked = []
    search.search_more = (lambda words: asked.append(words) or [Song("Right", "B", "right")],)
    result = search.find(songs["right"][:14 * RATE], ["right", "Right"])
    assert (result.title, result.certainty, asked) == ("Right", "confirmed", ["right"])


def test_official_releases_come_before_uploads(songs):
    search = finder(songs, Heard("Tune", "Coverer", "", "", 0.04))
    search.search = lambda words: [Song("Tune", "Real", "right")] if words == "Tune" else []
    search.search_more = (lambda words: [Song("Somebody's mashup", "X", "right")],)
    assert search.find(songs["right"][:14 * RATE]).artist == "Real"


def test_upload_leads_to_the_official_song(songs):
    search = finder(songs)
    search.search = lambda words: [Song("Right", "Band", "right")] if words == "Band - Right" else []
    search.search_more = (lambda words: [Song("Band - Right [tape rip]", "uploader", "right")],)
    assert search.find(songs["right"][:14 * RATE], ["right tape"]).artist == "Band"


def test_one_song_is_not_called_a_mashup(songs):
    mashup = songs["right"] + songs["other"]
    catalogue = {"right x other": Song("Right X Other", "DJ", "mashup"), "right": Song("Right", "B", "right")}
    search = finder({**songs, "mashup": mashup})
    search.search = lambda words: [catalogue[words]] if words in catalogue else []
    assert search.find(songs["right"][:14 * RATE], ["right x other"]).title == "Right"
    assert search.find(mashup[:14 * RATE], ["right x other"]).title == "Right X Other"


def noise(seconds, seed=9):
    return np.random.default_rng(seed).normal(0, 0.2, int(seconds * RATE)).astype(np.float32)


def test_voice_in_the_middle_is_removed(songs):
    music = songs["right"][:16 * RATE]
    voice = tune(77, 16)[:len(music)] * 8
    both = np.stack([music + voice, voice - 0.6 * music], 1)
    clip = Clip.from_sides(both)
    assert compare(picture(clip.samples), picture(songs["right"])).score < find.SAME_RECORDING
    search = finder(songs, None, None, Heard("Right", "B", "", "right", 0.0))
    result = search.find(clip)
    assert (result.title, result.certainty, result.lookups) == ("Right", "confirmed", 3)


def test_one_exact_answer_is_checked_again_without_the_voice(songs):
    music, voice = songs["right"][:16 * RATE], songs["wrong"][:16 * RATE] * 6
    clip = Clip.from_sides(np.stack([music + voice, voice - 0.6 * music], 1))
    sampled = Heard("Speech", "Z", "", "", 0.0)
    result = finder(songs, sampled, Heard("Right", "B", "", "right", 0.0)).find(clip)
    assert (result.title, result.certainty, result.lookups) == ("Right", "confirmed", 2)
    result = finder(songs, sampled).find(clip)
    assert (result.title, result.certainty, result.lookups) == ("Speech", "likely", 2)
    assert finder(songs).find(clip).lookups == 14


def test_mono_has_no_voice_to_remove(songs):
    music = songs["right"][:5 * RATE]
    assert Clip.from_sides(np.stack([music, music], 1)).without_voice() is None
    assert Clip.from_sides(np.stack([music, music * 0.98], 1)).without_voice() is None


def test_known_songs_need_no_lookup(songs, tmp_path):
    history = History(tmp_path / "h.jsonl", tmp_path / "r")
    finder(songs, Heard("Right", "B", "l", "right", 0.0), history=history).find(songs["right"][:16 * RATE])
    again = finder(songs, history=history).find(change(songs["right"][:20 * RATE], 1.2, 1.2))
    assert (again.title, again.lookups, again.certainty) == ("Right", 0, "confirmed")
    assert finder(songs, history=history).find(songs["wrong"][:14 * RATE]).title == ""
    assert [s["edit"] for s in history.songs()] == ["sped up to 1.20x", "normal speed"]
    assert (tmp_path / "h.jsonl").stat().st_mode & 0o077 == 0
    with open(tmp_path / "h.jsonl", "a") as file:
        file.write('{"title": "cut')
    assert len(history.songs()) == 2
    history.add({"title": "Bad", "artist": "Z"})
    history.remember({"title": "Bad", "artist": "Z"}, picture(songs["wrong"]), tone(songs["wrong"]))
    assert history.wrong() == "Bad" and len(history.songs()) == 2 and len(history.known()) == 1
    assert (tmp_path / "h.jsonl").stat().st_mode & 0o077 == 0
    history.add(history.songs()[0])
    assert len(history.songs()) == 2
    history.clear()
    assert history.wrong() == ""
    assert history.songs() == [] and history.known() == []


def test_words_prove_a_cover_but_a_recording_is_still_preferred(songs):
    clip = songs["right"][:14 * RATE]
    sung = FakeWords("Tune", on=True)
    result = finder(songs, sung=sung).find(clip, ["Tune (Cover)", "Tune"])
    assert (result.title, result.artist, result.certainty, result.lookups) == ("Tune", "Writer", "words", 1)
    assert sung.reads == 1
    result = finder(songs, Heard("Right", "B", "", "right", 0.0), sung=sung).find(clip, ["Tune"])
    assert (result.title, result.certainty) == ("Right", "confirmed")
    result = finder(songs, Heard("Tune (Remix)", "Z", "", "", 0.02), sung=sung).find(clip)
    assert (result.title, result.certainty) == ("Tune", "words")


def test_words_are_compared_by_letters():
    text = "Hello darkness, my old friend\nI've come to talk with you again"
    assert words.share("hello darkness my old friend ive come to talk", text) > 0.9
    assert words.share("an entirely different song about summer rain", text) < words.SAME_WORDS
    assert words.share("hello darkness", text) == 0.0  # too little to go by
    songs = [words.Lyrics("Real - S", a, text) for a in ("Copy", "Real", "Real")]
    assert words.match(["", "hello darkness my old friend ive come to talk"], songs) == words.Lyrics("S", "Real", text)
    assert words.match([""], songs) is None


def test_effects(songs):
    song = songs["right"][:16 * RATE] + noise(16) * 0.2
    plain = tone(song)
    assert effects(plain, plain, 0) == []
    assert effects(tone(change(song, 1.25, 1.25)), plain, 3.86) == []
    spectrum = np.fft.rfft(song)
    freq = np.fft.rfftfreq(len(song), 1 / RATE)
    assert effects(tone(np.fft.irfft(spectrum * (freq < 1500))), plain, 0) == ["muffled"]
    assert effects(tone(np.fft.irfft(spectrum * np.where(freq < 160, 6, 1))), plain, 0) == ["bass boosted"]
    turn = 0.5 + 0.45 * np.sin(2 * np.pi * np.arange(len(song)) / RATE / 8)
    assert goes_round(song * turn, song * (1 - turn)) and not goes_round(song, song * 0.5)


def test_names_from_player():
    def player(title, *artists):
        return {"xesam:title": {"data": title}, "xesam:artist": {"data": list(artists)}}
    assert _names_from_player(player("Song - YouTube", "Channel")) == ["Song Channel", "Song"]
    assert _names_from_player(player("(3) Song")) == ["Song"]
    assert _names_from_player(player("YouTube")) == [] and _names_from_player({}) == []


def test_stereo_file(tmp_path, songs):
    import wave
    both = np.stack([songs["right"][:3 * RATE], songs["wrong"][:3 * RATE]], 1)
    with wave.open(str(tmp_path / "s.wav"), "wb") as file:
        file.setparams((2, 2, RATE, 0, "NONE", ""))
        file.writeframes((both * 32767).astype("<i2").tobytes())
    clip = load_clip(tmp_path / "s.wav")
    assert len(clip.samples) == 3 * RATE and np.abs(clip.left - both[:, 0]).max() < 1e-3


def test_one_unproven_answer_is_unsure_and_two_are_likely(songs):
    clip = songs["right"][:14 * RATE]
    heard = Heard("Elsewhere", "D", "", "", 0.02)
    assert finder(songs, heard).find(clip).certainty == "unsure"
    result = finder(songs, None, heard, heard).find(clip)
    assert (result.certainty, result.lookups, result.speed) == ("likely", 3, None)


def test_names_need_the_recording_to_match(songs):
    clip = songs["right"][:14 * RATE]
    assert finder(songs, listed=[Song("Right", "B", "right")]).find(clip, ["right"]).lookups == 0
    assert finder(songs, listed=[Song("Wrong", "A", "wrong")]).find(clip, ["wrong"]).title == ""


def test_mashup_names_are_split_and_each_song_is_checked(songs):
    both = change(songs["right"][:16 * RATE], 1.1, 1.1)
    both = both + change(songs["other"][:16 * RATE], 1.1, 1.1)[:len(both)]
    catalogue = {"right": Song("Right", "B", "right"), "other": Song("Other", "C", "other"),
                 "wrong": Song("Wrong", "A", "wrong")}
    search = finder(songs)
    search.search = lambda words: [catalogue[words]] if words in catalogue else []
    result = search.find(both, ["right x wrong x other"])
    # The one that fits best is named first.
    assert {f"{result.title} by {result.artist}", *result.mixed_with} == {"Right by B", "Other by C"}
    assert result.lookups == 0
    assert find.parts_of("X Gon' Give It") == [] and find.parts_of("a song x b side") == ["a song", "b side"]


def test_lookups_stop_at_the_limit_and_failure_is_not_no_match(songs):
    clip = songs["right"][:14 * RATE]
    result = finder(songs).find(clip)
    assert (result.title, result.lookups, result.problem) == ("", 11, "")
    assert finder(songs, LookupFailed("offline")).find(clip).problem == "offline"


def test_every_lookup_is_twelve_seconds(songs):
    search = finder(songs)
    search.find(change(songs["right"][:20 * RATE], 1.25, 1.25))
    assert {len(wav) for wav in search.shazam.sent} == {12 * 16000 * 2 + 44}


def test_short_clip_works(songs):
    assert finder(songs).find(songs["right"][:4 * RATE]).title == ""


class Clock:
    def __init__(self):
        self.now, self.slept = 1000.0, []

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


def test_pace_is_kept_between_runs(tmp_path):
    clock = Clock()

    def new():
        return Shazam(send=lambda wav: {"matches": []}, cache=tmp_path / "c.json",
                      clock=lambda: clock.now, sleep=clock.sleep)

    for _ in range(3):
        assert new().ask(b"") is None
    assert clock.slept == []
    new().ask(b"")
    assert clock.slept == [60.0]


def test_refusal_is_retried_then_reported(tmp_path):
    from shazamio import RateLimited

    clock, calls = Clock(), []

    def send(wav):
        calls.append(1)
        raise RateLimited("no")

    with pytest.raises(LookupFailed, match="refusing"):
        Shazam(send=send, cache=tmp_path / "c", clock=lambda: clock.now, sleep=clock.sleep).ask(b"")
    assert len(calls) == 4


def test_parse():
    heard = parse({"track": {"title": "T", "subtitle": "A", "url": "u", "hub": {"actions": [
        {"type": "applemusicplay"}, {"type": "uri", "uri": "https://x/p.m4a"}]}},
        "matches": [{"timeskew": -0.02, "frequencyskew": 0.01}]})
    assert heard == Heard("T", "A", "u", "https://x/p.m4a", 0.02)
    assert parse({"matches": []}) is None


@pytest.mark.parametrize("speed,semitones,words", [
    (1.25, 3.9, "sped up to 1.25x"), (0.8, -3.9, "slowed to 0.80x"), (1, 0, "normal speed"),
    (1.2, 0, "1.20x speed"), (1, -3, "pitch down 3 semitones"),
    (0.85, 1, "0.85x speed, pitch up 1 semitone")])
def test_describe(speed, semitones, words):
    assert describe(speed, semitones) == words


def test_names_from_page():
    assert names_from({"track": "original sound", "extractor": "TikTok", "title": "lol"}) == []
    assert names_from({"track": "som original Sodium", "extractor": "TikTok"}) == []
    assert names_from({"track": "Levels", "artists": ["Avicii"], "extractor": "youtube",
                       "title": "Levels sped up"}) == ["Levels Avicii", "Levels sped up"]
    assert is_link("https://a.b/c") and not is_link("file:///etc/passwd") and not is_link("-x")


def test_load_reads_files_named_like_options(tmp_path, songs):
    (tmp_path / "a:b.wav").write_bytes(to_wav(songs["right"][:2 * RATE], RATE))
    assert len(load(tmp_path / "a:b.wav")) == 2 * RATE


def test_file_without_audio(tmp_path):
    (tmp_path / "text.txt").write_text("hello")
    with pytest.raises(AudioError, match="no audio"):
        load(tmp_path / "text.txt")


def test_window_only_answers_its_own_page(tmp_path):
    job = window.Job(History(tmp_path / "h", tmp_path / "r"))
    server, address = window.make_server(job)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base, key = address.rsplit("/", 1)
    try:
        assert key.encode() in urllib.request.urlopen(address).read()
        for path, headers, data in [("/", {}, None), ("/state", {}, None), ("/listen", {}, b""), ("/history", {}, None),
                                    ("/forget", {}, b""), ("/wrong", {}, b""), ("/ready", {}, b"on"),
                                    ("/state", {"X-Key": key, "Host": "evil.example"}, None)]:
            with pytest.raises(urllib.error.HTTPError):
                urllib.request.urlopen(urllib.request.Request(base + path, data, headers))
        assert job.state["busy"] is False
        request = urllib.request.Request(base + "/state", headers={"X-Key": key})
        assert json.load(urllib.request.urlopen(request))["busy"] is False
        with pytest.raises(urllib.error.HTTPError, match="400"):
            urllib.request.urlopen(urllib.request.Request(base + "/link", b"file:///x", {"X-Key": key}))
    finally:
        server.shutdown()
