# Better Music Finder

Names a song even when it is sped up, slowed, pitched, talked over or part of a mashup.

```
$ better-music-finder "https://www.tiktok.com/..."

Levels by Avicii
This clip: sped up to 1.25x
Confirmed: it matches the real recording.
```

## Use

You need Python 3.10 or newer and [ffmpeg](https://ffmpeg.org) with rubberband, which most Linux packages include.

```bash
pip install .                  # or pip install '.[lyrics]' to recognise covers by their words

better-music-finder                 # open the window
better-music-finder clip.mp3        # a file, audio or video
better-music-finder "https://..."   # a TikTok, YouTube or other link
better-music-finder --listen        # whatever this computer is playing
better-music-finder --mic           # the microphone
better-music-finder --history       # songs found before (--forget deletes them)
better-music-finder --wrong         # forget the last song, if it was wrong
```

The window can also keep the last 30 seconds ready, for a song that just ended.

Listening needs PipeWire, which most current Linux desktops use. Files and links should work elsewhere, but only Linux
has been tested.

## How it works

1. It works out how far the clip is from standard tuning. Speeding a song up puts it out of tune, so this leaves only
   a few speeds to try.
2. It undoes the most likely edits and asks Shazam, with four guesses in each lookup.
3. It compares the clip with the real recording at every speed and pitch: a 30-second preview from Apple
   or Deezer, or else the track on SoundCloud. Shazam often names a
   cover, a remix or a wrong song for edited audio. This step catches that, and gives the exact edit.

Before asking Shazam, it tries songs it found before, then names from the page, from TikTok comments, or from the player
when listening. A name is only believed when step 3 agrees.

If someone talks over the song, it also tries with the middle of the stereo sound removed, which is where voices are.

With the `lyrics` extra, it reads the sung words with [faster-whisper](https://github.com/SYSTRAN/faster-whisper) and
compares them with [LRCLIB](https://lrclib.net). This is how a cover can be named, as long as something gives its title.
In a test on 10 real covers at 3 speeds, it accepted the right song 28 times of 30 and never a wrong one.

## Results

24 clips from 12 well-known songs, in December 2026. Each was sped up, slowed with echo, pitched, changed in tempo, buried
in noise or filtered like a phone speaker.

| | Right song and artist | Right title, but a cover or bootleg | Wrong song | Nothing |
|---|---|---|---|---|
| One plain Shazam lookup | 5 | 8 | 4 | 7 |
| Better Music Finder, first run | 21 | 0 | 0 | 3 |
| Better Music Finder, now | 23 | 0 | 0 | 1 |

The three misses in the first run had the pitch raised and the tempo lowered separately. They led to two fixes, and only
those three clips were run again. One of them was checked by replaying Shazam's recorded answers. Three new clips with
other pitch and tempo mixes were also found, one of them in a replay.

This is a small test, and it favours the "confirmed" step, because the clips were cut from the previews it compares with.

## Good to know

- "Confirmed" means the recording matched. "The sung words match" means it is probably a cover or live version. "Likely" means separate lookups agreed. "Not sure" means one lookup said so.
- A clip can only be confirmed when it overlaps the part of the song in a preview, or when the track is on
  SoundCloud.
- Shazam allows about three lookups a minute, so a hard clip can take four minutes or more. Easy ones take seconds.
- It uses Shazam through [shazamio](https://github.com/shazamio/ShazamIO), which is not official and could stop working.
  Using it may break Shazam's terms.
- Shazam gets a fingerprint of the clip, not the sound. Song names, including titles from your player when
  listening, are searched on Apple's site, Deezer, SoundCloud and LRCLIB. The words are read on your computer.
- What it records and downloads is deleted straight after. The list of songs and small pictures of their sound, used to
  recognise them again, stay on your computer until you delete them.
- It can't find songs that neither Shazam nor a name on the page leads to.

## Tests

```bash
pip install -e '.[dev]' && pytest
```

## License

MIT. See [LICENSE](LICENSE). Parts are adapted from HearShape, see [THIRD_PARTY.md](THIRD_PARTY.md).
