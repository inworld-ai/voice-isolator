# Copyright 2026 Inworld AI
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Only the decodable audio files of the examples folder are offered."""

import json
import pathlib

import numpy as np
import pytest
import soundfile as sf

import example_audio


def test_load_lists_audio_files_in_name_order_labelled_by_name(
        example_directory):
    (example_directory / "private-note.txt").write_text("Not for the browser.",
                                                        encoding="utf-8")
    (example_directory / "nested").mkdir()
    (example_directory / "nested" / "inner.wav").write_bytes(
        (example_directory / "synthetic_silence.wav").read_bytes())
    for name in ("sample_10.flac", "sample_2.wav"):
        sf.write(example_directory / name, np.zeros(4800), 48000)

    examples = example_audio.load_examples(example_directory)

    assert examples.rows == [[str(example_directory / "sample_2.wav")],
                             [str(example_directory / "sample_10.flac")],
                             [str(example_directory / "synthetic_silence.wav")]]
    assert examples.labels == ["sample_2", "sample_10", "synthetic_silence"]
    # no manifest: no sample asks anything of the page
    assert examples.policies == [None] * 3


def test_a_manifest_names_a_sample_and_says_what_picking_it_sets(
        example_directory):
    sf.write(example_directory / "song.flac", np.zeros((4800, 2)), 48000)
    (example_directory / "manifest.json").write_text(json.dumps([
        {
            "file": "song.flac",
            "label": " A song ",
            "policy": "vocals",
            "source": "a key the demo does not read"
        },
        {
            "file": "synthetic_silence.wav"
        },
    ]),
                                                     encoding="utf-8")

    examples = example_audio.load_examples(example_directory)

    assert examples.rows == [[str(example_directory / "song.flac")],
                             [str(example_directory / "synthetic_silence.wav")]]
    # a label when the manifest gives one, the file's name when it does not
    assert examples.labels == ["A song", "synthetic_silence"]
    assert examples.policies == ["vocals", None]


@pytest.mark.parametrize("manifest, message", [
    ("not json", "Cannot read manifest.json"),
    ('{"file": "synthetic_silence.wav"}', "list of objects"),
    ('[{"label": "no file"}]', "list of objects"),
    ('[{"file": "gone.wav"}]', "does not hold: gone.wav"),
    ('[{"file": "synthetic_silence.wav"}, {"file": "synthetic_silence.wav"}]',
     "twice"),
    ('[{"file": "synthetic_silence.wav", "label": " "}]', "label"),
    ('[{"file": "synthetic_silence.wav", "policy": 3}]', "policy"),
])
def test_a_manifest_that_cannot_be_followed_is_refused(example_directory,
                                                       manifest, message):
    (example_directory / "manifest.json").write_text(manifest, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        example_audio.load_examples(example_directory)


def test_a_linked_manifest_is_refused(example_directory):
    target = example_directory.parent / "elsewhere.json"
    target.write_text("[]", encoding="utf-8")
    (example_directory / "manifest.json").symlink_to(target)

    with pytest.raises(ValueError, match="regular"):
        example_audio.load_examples(example_directory)


@pytest.mark.parametrize("kind", ["missing", "empty"])
def test_load_requires_a_folder_with_audio(tmp_path, kind):
    directory = tmp_path / "examples"
    if kind == "empty":
        directory.mkdir()
        (directory / "note.txt").write_text("no audio", encoding="utf-8")

    with pytest.raises(ValueError, match="No example"):
        example_audio.load_examples(directory)


def test_load_rejects_linked_audio(example_directory):
    target = example_directory.parent / "private.wav"
    target.write_bytes(
        (example_directory / "synthetic_silence.wav").read_bytes())
    (example_directory / "linked.wav").symlink_to(target)

    with pytest.raises(ValueError, match="regular"):
        example_audio.load_examples(example_directory)


def test_bundled_examples_load_with_distinct_labels():
    examples = example_audio.load_examples(example_audio.DEFAULT_DIRECTORY)

    assert examples.rows and len(examples.rows) == len(examples.labels)
    assert len(set(examples.labels)) == len(examples.labels)
    for row, policy in zip(examples.rows, examples.policies):
        info = sf.info(row[0])
        assert info.samplerate == 48000, row[0]
        # a song is stereo and picks the vocals policy; speech is mono
        assert info.channels == (2 if policy == "vocals" else 1), row[0]
    # the two the quick start names stay, under their own names
    assert examples.labels[-2:] == ["sample_14", "sample_15"]


def test_the_bundled_manifest_holds_only_what_the_demo_reads():
    # the folder is published with the repository: the manifest says how a
    # sample is shown and what it sets, and nothing about where audio is from
    path = pathlib.Path(example_audio.DEFAULT_DIRECTORY) / "manifest.json"

    entries = json.loads(path.read_text(encoding="utf-8"))

    assert entries
    for entry in entries:
        assert set(entry) <= {"file", "label", "policy"}, entry
        assert entry["policy"] in ("foreground", "both", "vocals"), entry


def _replace_audio(directory, name, content):
    (directory / "synthetic_silence.wav").unlink()
    (directory / name).write_bytes(content)


@pytest.mark.parametrize("suffix", ["wav", "flac", "mp3", "ogg"])
@pytest.mark.parametrize(
    "content",
    [b'{"private": "sidecar content"}', b"<html>Private note</html>"])
def test_load_rejects_disguised_sidecars(example_directory, suffix, content):
    _replace_audio(example_directory, "disguised." + suffix, content)

    with pytest.raises(ValueError, match="Cannot decode example audio"):
        example_audio.load_examples(example_directory)


@pytest.mark.parametrize("suffix,format_name,subtype",
                         [("wav", "WAV", "PCM_16"), ("flac", "FLAC", "PCM_16"),
                          ("mp3", "MP3", "MPEG_LAYER_III"),
                          ("ogg", "OGG", "VORBIS")])
def test_load_accepts_decodable_advertised_formats(example_directory, tmp_path,
                                                   suffix, format_name,
                                                   subtype):
    if not sf.check_format(format_name, subtype):
        pytest.skip(f"libsndfile cannot encode the {format_name} test fixture")
    source = tmp_path / ("generated." + suffix)
    sf.write(source, np.zeros(4800), 48000, format=format_name, subtype=subtype)
    _replace_audio(example_directory, source.name, source.read_bytes())

    examples = example_audio.load_examples(example_directory)

    assert examples.rows == [[str(example_directory / source.name)]]


def test_load_rejects_valid_audio_with_a_mismatched_suffix(example_directory):
    content = (example_directory / "synthetic_silence.wav").read_bytes()
    _replace_audio(example_directory, "wrong.flac", content)

    with pytest.raises(ValueError, match="format does not match"):
        example_audio.load_examples(example_directory)


@pytest.mark.parametrize("kind", ["truncated", "empty", "nonfinite"])
def test_load_rejects_invalid_audio_payloads(example_directory, tmp_path, kind):
    source = tmp_path / "invalid.wav"
    samples = np.array([float("nan")]) if kind == "nonfinite" else np.zeros(0)
    sf.write(source, samples, 48000, subtype="FLOAT")
    content = source.read_bytes()
    if kind == "truncated":
        content = content[:14]
    _replace_audio(example_directory, source.name, content)

    with pytest.raises(ValueError, match="decode|empty|non-finite"):
        example_audio.load_examples(example_directory)
