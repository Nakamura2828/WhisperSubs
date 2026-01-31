# WhisperSubs

A command-line tool for creating Japanese subtitle files from audio or video using AI.

## What It Does

Transcribes Japanese speech from audio/video files and outputs properly formatted SRT subtitle files using the Kotoba Whisper v2.0 model.

## Requirements

- Python 3.8+
- CUDA-compatible GPU (optional, but recommended for faster processing)
- FFmpeg (for handling various media formats)

## Installation

1. Clone this repository
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## How to Use

Basic usage:
```bash
python make_subs.py input/your_video.mp4
```

Specify output location:
```bash
python make_subs.py input/your_video.mp4 -o output/my_subtitles.srt
```

Keep temporary audio file:
```bash
python make_subs.py input/your_video.mp4 --keep-temp
```

## Features

- **Automatic Format Detection**: Handles both audio and video files
- **Japanese Optimized**: Uses Kotoba Whisper v2.0, specifically trained for Japanese
- **GPU Acceleration**: Automatically uses CUDA if available
- **SRT Format Output**: Creates industry-standard subtitle files
- **Timestamp Accuracy**: Returns word-level timestamps for precise synchronization

## Supported Formats

- **Video**: MP4, MKV, AVI, MOV, WebM, FLV
- **Audio**: WAV, MP3, FLAC, AAC, OGG, M4A

## Technical Details

- **Model**: kotoba-tech/kotoba-whisper-v2.0
- **Task**: Automatic Speech Recognition (ASR) with timestamps
- **Language**: Japanese (ja)
- **Backend**: PyTorch with Transformers pipeline

