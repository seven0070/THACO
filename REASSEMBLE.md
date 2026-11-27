# Reassembling the THACO archives

The three THACO release zips are stored in `archives/` as base64 text parts
(GitHub pushes from this workspace cannot carry binary files directly, so each
zip was encoded and split into 4 MB parts).

To rebuild a zip, concatenate its parts in order and decode:

```sh
cat archives/THACO-v24.5-Cognitive-OS.zip.b64.part* | base64 -d > THACO-v24.5-Cognitive-OS.zip
cat archives/THACO-v25.0-Neural-Intelligence-Research.zip.b64.part* | base64 -d > THACO-v25.0-Neural-Intelligence-Research.zip
cat archives/THACO-v25.1-Ruflo-Sensory-Research.zip.b64.part* | base64 -d > THACO-v25.1-Ruflo-Sensory-Research.zip
```

Then verify the rebuilt zips against the recorded checksums:

```sh
sha256sum -c SHA256SUMS.txt
```

All three lines should report `OK`.
