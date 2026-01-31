"""
This is a tool to create subtitles in SRT format from input media, specifically for transcribing Japanese
"""

import argparse
import os
from pathlib import Path
import torch
from transformers import pipeline
from pydub import AudioSegment
import subprocess


class WhisperTranscriber:
    """Handles Japanese speech transcription using Kotoba Whisper model."""

    def __init__(self):
        self.pipe = None
        self.model_id = "kotoba-tech/kotoba-whisper-v2.0"
        self.generate_kwargs = {"language": "ja", "task": "transcribe"}

    def load_model(self):
        """Lazy load the model only when needed."""
        if self.pipe is not None:
            return

        print(f"Loading model: {self.model_id}...")
        torch_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        model_kwargs = {"attn_implementation": "sdpa"} if torch.cuda.is_available() else {}

        self.pipe = pipeline(
            "automatic-speech-recognition",
            model=self.model_id,
            torch_dtype=torch_dtype,
            device=device,
            model_kwargs=model_kwargs
        )
        print(f"Model loaded on {device}")

    def transcribe(self, audio_path, chunk_length=30):
        """Transcribe audio file and return result with timestamps.

        Args:
            audio_path: Path to audio file
            chunk_length: Length of audio chunks in seconds (default: 30)

        Uses chunking with overlap (stride) to maintain continuous timestamps
        across long audio files.
        """
        self.load_model()
        return self.pipe(
            str(audio_path),
            return_timestamps=True,
            chunk_length_s=chunk_length,
            stride_length_s=(4, 2),  # (left_stride, right_stride) for overlap
            generate_kwargs=self.generate_kwargs
        )

def ensure_directories():
    """Create required directories if they don't exist."""
    for directory in ['input', 'temp', 'output']:
        Path(directory).mkdir(exist_ok=True)


def detect_file_type(file_path):
    """Detect if file is audio or video based on extension."""
    audio_extensions = {'.wav', '.mp3', '.flac', '.aac', '.ogg', '.m4a'}
    video_extensions = {'.mp4', '.mkv', '.avi', '.mov', '.webm', '.flv'}

    ext = Path(file_path).suffix.lower()
    if ext in audio_extensions:
        return 'audio'
    elif ext in video_extensions:
        return 'video'
    else:
        # Let pydub try to handle it
        return 'unknown'


def extract_audio(input_file, output_file=None, skip_start=0):
    """Extract audio from video file or convert audio to WAV format.

    Why WAV? Whisper models expect raw audio data, and WAV is uncompressed,
    making it easier to process. The temporary file will be cleaned up later.

    Args:
        input_file: Path to input audio/video file
        output_file: Path to output WAV file
        skip_start: Number of seconds to skip from the beginning
    """
    if output_file is None:
        output_file = Path("temp") / "temp_audio.wav"

    print(f"Extracting/converting audio from {input_file}...")
    try:
        # pydub can auto-detect format, no need to specify
        audio = AudioSegment.from_file(input_file)

        # Skip the first N seconds if requested
        if skip_start > 0:
            skip_ms = int(skip_start * 1000)
            audio = audio[skip_ms:]
            print(f"Skipped first {skip_start} seconds of audio")

        audio.export(output_file, format="wav")
        print(f"Audio saved to {output_file}")
        return output_file
    except Exception as e:
        raise RuntimeError(f"Failed to extract audio: {e}")


def isolate_vocals(audio_file, output_file=None):
    """Use Demucs to isolate vocals from audio, removing background music.

    This preprocessing step can improve transcription quality for content with
    heavy background music, though it won't fix timestamp drift issues.

    Args:
        audio_file: Path to input WAV file
        output_file: Path to output vocals-only WAV file

    Returns:
        Path to the isolated vocals file

    Uses the htdemucs model which downloads ~80MB on first use.
    """
    if output_file is None:
        output_file = Path("temp") / "vocals.wav"

    print("Isolating vocals with Demucs (this may take a while on first run)...")

    try:
        # Run demucs via subprocess
        # -n htdemucs: use the hybrid transformer model (best quality)
        # --two-stems vocals: only separate vocals (faster than full 4-stem separation)
        # -o temp: output to temp directory
        cmd = [
            "demucs",
            "-n", "htdemucs",
            "--two-stems", "vocals",
            "-o", "temp",
            str(audio_file)
        ]

        result = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8')

        if result.returncode != 0:
            raise RuntimeError(f"Demucs failed: {result.stderr}")

        # Demucs outputs to: temp/htdemucs/<audio_filename_without_ext>/vocals.wav
        audio_stem = Path(audio_file).stem
        demucs_output = Path("temp") / "htdemucs" / audio_stem / "vocals.wav"

        if not demucs_output.exists():
            raise RuntimeError(f"Demucs output not found at expected location: {demucs_output}")

        # Move the vocals file to our desired location
        demucs_output.rename(output_file)

        # Clean up the htdemucs directory structure
        htdemucs_dir = Path("temp") / "htdemucs"
        if htdemucs_dir.exists():
            import shutil
            shutil.rmtree(htdemucs_dir)

        print(f"Vocals isolated and saved to {output_file}")
        return output_file

    except FileNotFoundError:
        raise RuntimeError(
            "Demucs not found. Please install with: pip install demucs\n"
            "Note: First run will download the htdemucs model (~80MB)"
        )
    except Exception as e:
        raise RuntimeError(f"Failed to isolate vocals: {e}")

def create_srt(result, output_file="subtitles.srt", debug=False, timestamp_offset=0.0):
    """Create SRT subtitle file from transcription result.

    Args:
        result: Whisper transcription result with chunks and timestamps
        output_file: Path to output SRT file
        debug: If True, print diagnostic info about timestamps
        timestamp_offset: Offset in seconds to add to all timestamps
    """
    if debug:
        print(f"\n=== Timestamp Analysis ===")
        print(f"Total chunks: {len(result['chunks'])}")

    prev_end = 0
    with open(output_file, 'w', encoding='utf-8') as f:
        for i, chunk in enumerate(result['chunks'], 1):
            # Handle both word-level and chunk-level timestamps
            timestamp = chunk.get('timestamp', (None, None))
            if isinstance(timestamp, (list, tuple)) and len(timestamp) >= 2:
                start = timestamp[0]
                end = timestamp[1]
            else:
                # Fallback: try to get from words if available
                words = chunk.get('words', [])
                if words:
                    start = words[0].get('timestamp', (None, None))[0] if words[0].get('timestamp') else None
                    end = words[-1].get('timestamp', (None, None))[1] if words[-1].get('timestamp') else None
                else:
                    start = end = None
            text = chunk['text'].strip()

            # Apply timestamp offset
            if start is not None:
                start = start + timestamp_offset
            if end is not None:
                end = end + timestamp_offset

            duration = end - start if end and start else 0
            gap = start - prev_end if start and prev_end else 0

            if debug and i <= 20:  # Show first 20 for debugging
                gap_str = f" (gap: {gap:.1f}s)" if gap > 1.0 else ""
                print(f"#{i:3d} | {start:7.2f}s -> {end:7.2f}s ({duration:5.2f}s){gap_str} | {text[:45]}")

            # Convert to SRT time format (HH:MM:SS,mmm)
            start_time = format_timestamp(start)
            end_time = format_timestamp(end)

            f.write(f"{i}\n")
            f.write(f"{start_time} --> {end_time}\n")
            f.write(f"{text}\n\n")

            prev_end = end if end else prev_end

    if debug:
        print(f"=== End Analysis ===\n")

def format_timestamp(seconds):
    if seconds is None:
        seconds = 0
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"

def main():
    """Main entry point for the subtitle creation tool."""
    parser = argparse.ArgumentParser(
        description="Create Japanese subtitles from audio/video files using Whisper AI"
    )
    parser.add_argument(
        "input_file",
        help="Path to input audio or video file"
    )
    parser.add_argument(
        "-o", "--output",
        help="Output SRT file path (default: output/subtitles.srt)",
        default="output/subtitles.srt"
    )
    parser.add_argument(
        "--keep-temp",
        action="store_true",
        help="Keep temporary audio files after processing (includes vocals if --isolate-vocals used)"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print diagnostic information about timestamps"
    )
    parser.add_argument(
        "--chunk-length",
        type=int,
        default=30,
        help="Audio chunk length in seconds (default: 30)"
    )
    parser.add_argument(
        "--timestamp-offset",
        type=float,
        default=0.0,
        help="Offset to add to all timestamps in seconds (can be negative)"
    )
    parser.add_argument(
        "--skip-start",
        type=float,
        default=0.0,
        help="Skip first N seconds of audio before transcription (timestamps will be adjusted)"
    )
    parser.add_argument(
        "--isolate-vocals",
        action="store_true",
        help="Use Demucs to isolate vocals from background music before transcription"
    )

    args = parser.parse_args()

    # Verify input file exists
    input_path = Path(args.input_file)
    if not input_path.exists():
        print(f"Error: Input file not found: {args.input_file}")
        return 1

    # Ensure directories exist
    ensure_directories()

    # Detect file type and extract/convert audio if needed
    file_type = detect_file_type(args.input_file)
    if file_type == 'video':
        audio_path = extract_audio(args.input_file, skip_start=args.skip_start)
        temp_file_created = True
    elif file_type == 'audio':
        # For audio files, we might still want to convert to WAV for consistency
        audio_path = extract_audio(args.input_file, skip_start=args.skip_start)
        temp_file_created = True
    else:
        print(f"Warning: Unknown file type, attempting to process: {args.input_file}")
        audio_path = extract_audio(args.input_file, skip_start=args.skip_start)
        temp_file_created = True

    # Optionally isolate vocals using Demucs
    vocals_file_created = False
    vocals_path = None
    if args.isolate_vocals:
        try:
            vocals_path = isolate_vocals(audio_path)
            vocals_file_created = True
            # Use the vocals-only audio for transcription
            final_audio_path = vocals_path
        except Exception as e:
            print(f"Warning: Vocal isolation failed, proceeding with original audio: {e}")
            final_audio_path = audio_path
    else:
        final_audio_path = audio_path

    try:
        # Initialize transcriber and run transcription
        transcriber = WhisperTranscriber()

        if args.debug:
            print(f"Using chunk_length={args.chunk_length}s with stride=(4,2)s")

        print("Transcribing audio (this may take a while)...")
        try:
            result = transcriber.transcribe(final_audio_path, chunk_length=args.chunk_length)
        except Exception as e:
            import traceback
            print(f"Transcription error details:")
            traceback.print_exc()
            raise

        # Create output directory if needed
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)

        # Generate SRT file
        # Combine skip_start and timestamp_offset
        total_offset = args.skip_start + args.timestamp_offset
        create_srt(result, args.output, debug=args.debug, timestamp_offset=total_offset)
        print(f"✓ Subtitles created successfully: {args.output}")
        return 0

    except Exception as e:
        print(f"Error during transcription: {e}")
        return 1

    finally:
        # Clean up temporary files unless --keep-temp flag is set
        if not args.keep_temp:
            # Clean up original temp audio file
            if temp_file_created:
                try:
                    if Path(audio_path).exists():
                        Path(audio_path).unlink()
                        print(f"Cleaned up temporary file: {audio_path}")
                except Exception as e:
                    print(f"Warning: Could not remove temporary file: {e}")

            # Clean up vocals file if it was created
            if vocals_file_created:
                try:
                    if Path(vocals_path).exists():
                        Path(vocals_path).unlink()
                        print(f"Cleaned up vocals file: {vocals_path}")
                except Exception as e:
                    print(f"Warning: Could not remove vocals file: {e}")
        else:
            # Keep-temp mode: show which files were retained
            print(f"\nTemporary files retained:")
            if temp_file_created and Path(audio_path).exists():
                print(f"  - Original audio: {audio_path}")
            if vocals_file_created and vocals_path and Path(vocals_path).exists():
                print(f"  - Isolated vocals: {vocals_path}")


if __name__ == "__main__":
    exit(main())