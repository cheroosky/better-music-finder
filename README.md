# Name That Edit

Names a song even when it is sped up, slowed, pitched or part of a mashup.

```
$ name-that-edit "https://www.tiktok.com/..."

Levels by Avicii
This clip: sped up to 1.25x
Confirmed: it matches the real recording.
```

## Use

You need Python 3.10 or newer and [ffmpeg](https://ffmpeg.org) with rubberband, which most Linux packages include.

```bash
pip install .

name-that-edit                 # open the window
name-that-edit clip.mp3        # a file, audio or video
name-that-edit "https://..."   # a TikTok, YouTube or other link
name-that-edit --listen        # whatever this computer is playing
name-that-edit --mic           # the microphone
```

Listening needs PipeWire, which most current Linux desktops use. Files and links should work elsewhere, but only Linux
has been tested.

## How it works

1. It works out how far the clip is from standard tuning. Speeding a song up puts it out of tune, so this leaves only
   a few speeds to try.
2. It undoes the most likely edits and asks Shazam, with four guesses in each lookup.
3. It compares the clip with the real recording's 30-second preview at every speed and pitch. Shazam often names a
   cover, a remix or a wrong song for edited audio. This step catches that, and gives the exact edit.

For links it first tries names from the page and from TikTok comments. These are only believed when step 3 agrees.

@@RESULTS@@

## Good to know

- "Confirmed" means the recording matched. "Likely" means separate lookups agreed. "Not sure" means one lookup said so.
- A clip can only be confirmed when it overlaps the part of the song in the preview.
- Shazam allows about three lookups a minute, so a hard clip can take three minutes or more. Easy ones take seconds.
- It uses Shazam through [shazamio](https://github.com/shazamio/ShazamIO), which is not official and could stop working.
- Shazam gets a fingerprint of the clip, not the sound. Song names are searched on Apple's site. Recordings and
  downloads are deleted straight after.
- It can't find songs that neither Shazam nor a name on the page leads to.

## Tests

```bash
pip install -e '.[dev]' && pytest
```

## License

MIT. See [LICENSE](LICENSE).
