"""
This is a tool to create subtitles from input media, specifically for transcribing Japanese.
Supports SRT and ASS output formats with speaker diarization.
"""

import argparse
from pathlib import Path
import torch
import numpy as np
from transformers import pipeline
from pydub import AudioSegment
import subprocess


class WhisperTranscriber:
    """Handles Japanese speech transcription using Kotoba Whisper v2.2 model.

    Features:
        - Speaker diarization (identifies who is speaking)
        - Punctuation (adds commas, periods, question marks)
        - GPU acceleration with CUDA
    """

    def __init__(self):
        self.pipe = None
        self.model_id = "kotoba-tech/kotoba-whisper-v2.2"

    def load_model(self):
        """Lazy load the model only when needed."""
        if self.pipe is not None:
            return

        print(f"Loading model: {self.model_id}...")
        torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        model_kwargs = {"attn_implementation": "sdpa"} if torch.cuda.is_available() else {}

        # IMPORTANT: Don't specify task - let v2.2's custom pipeline load automatically
        # Specifying "automatic-speech-recognition" forces the standard ASR pipeline
        # instead of v2.2's custom pipeline that supports diarization/punctuation
        self.pipe = pipeline(
            model=self.model_id,
            torch_dtype=torch_dtype,
            device=device,
            model_kwargs=model_kwargs,
            trust_remote_code=True,
        )
        print(f"Model loaded on {device}")

    def transcribe(self, audio_path, chunk_length=45, add_punctuation=False,
                   min_speakers=None, max_speakers=None):
        """Transcribe audio file and return result with timestamps and speaker IDs.

        Args:
            audio_path: Path to audio file
            chunk_length: Length of audio chunks in seconds (default: 45, optimized for timestamp accuracy)
            add_punctuation: Add punctuation to output (commas, periods, etc.)
            min_speakers: Minimum number of speakers for diarization
            max_speakers: Maximum number of speakers for diarization

        Returns:
            Dict with transcription results including speaker-organized chunks
        """
        self.load_model()

        # Build pipeline kwargs matching HuggingFace demo style
        # v2.2's custom pipeline accepts these parameters directly
        pipe_kwargs = {
            "chunk_length_s": chunk_length,
        }

        # Add punctuation if requested
        if add_punctuation:
            pipe_kwargs["add_punctuation"] = True

        # Add speaker constraints if specified
        if min_speakers is not None:
            pipe_kwargs["min_speakers"] = min_speakers
        if max_speakers is not None:
            pipe_kwargs["max_speakers"] = max_speakers

        # Pass file path directly (as shown in HF demo)
        # v2.2's custom pipeline handles audio loading internally
        return self.pipe(str(audio_path), **pipe_kwargs)


def normalize_transcription_result(result, debug=False):
    """Convert v2.2 speaker-organized output to unified format.

    Kotoba Whisper v2.2 returns speaker-organized results:
        {'chunks/SPEAKER_00': [...], 'speaker_ids': [...], ...}

    This function normalizes it to:
        {'chunks': [...], 'has_speakers': True, 'speaker_ids': [...]}

    Args:
        result: Raw transcription result from v2.2 pipeline
        debug: Print raw result structure for debugging

    Returns:
        Normalized dict with 'chunks' list sorted by timestamp,
        'has_speakers' bool, and 'speaker_ids' list
    """
    if debug:
        print("\n=== Raw v2.2 Result Keys ===")
        print(f"Keys: {list(result.keys())}")
        # Show first chunk from each key to understand the format
        for key in result.keys():
            if isinstance(result[key], list) and len(result[key]) > 0:
                print(f"\n{key} (first item): {result[key][0]}")
            elif isinstance(result[key], str) and len(result[key]) < 200:
                print(f"\n{key}: {result[key]}")
        print("=== End Raw Result ===\n")

    # Check if this is v2.2 diarized output
    if 'speaker_ids' in result:
        # Use the 'chunks' key directly - it's already sorted and has all chunks
        # This is cleaner than merging per-speaker chunks
        raw_chunks = result.get('chunks', [])
        speaker_ids = result.get('speaker_ids', [])

        all_chunks = []
        invalid_count = 0

        for chunk in raw_chunks:
            timestamp = chunk.get('timestamp', [0, 0])
            if isinstance(timestamp, list):
                timestamp = tuple(timestamp)

            start, end = timestamp[0], timestamp[1]

            # Filter out invalid timestamps (v2.2 bug: some speakers get massive negative values)
            # Valid timestamps should be non-negative and reasonable (< 24 hours = 86400s)
            if start is not None and (start < 0 or start > 86400):
                invalid_count += 1
                continue
            if end is not None and (end < 0 or end > 86400):
                invalid_count += 1
                continue

            all_chunks.append({
                'text': chunk['text'],
                'timestamp': timestamp,
                'speaker_id': chunk.get('speaker_id', '')
            })

        if invalid_count > 0 and debug:
            print(f"WARNING: Filtered out {invalid_count} chunks with invalid timestamps (v2.2 bug)")

        # Sort by start timestamp (should already be sorted, but ensure consistency)
        all_chunks.sort(key=lambda x: x['timestamp'][0] if x['timestamp'][0] is not None else 0)

        return {
            'text': result.get('text', ''),
            'chunks': all_chunks,
            'has_speakers': True,
            'speaker_ids': speaker_ids
        }
    else:
        # Standard format (no diarization or legacy v2.0 format)
        return {
            'text': result.get('text', ''),
            'chunks': result.get('chunks', []),
            'has_speakers': False,
            'speaker_ids': []
        }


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
        # Delete existing file first to avoid WinError 183
        if Path(output_file).exists():
            Path(output_file).unlink()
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


def detect_speech_segments(audio_path, min_speech_duration_ms=250, min_silence_duration_ms=100):
    """Use Silero VAD to detect speech segments in audio.

    Args:
        audio_path: Path to audio file (WAV format recommended)
        min_speech_duration_ms: Minimum duration of speech segment to keep
        min_silence_duration_ms: Minimum silence duration between segments

    Returns:
        List of dicts with 'start' and 'end' timestamps in seconds
    """
    try:
        from silero_vad import load_silero_vad, get_speech_timestamps, read_audio

        print("Running Voice Activity Detection with Silero VAD...")

        # Load VAD model (downloads ~1.5MB on first use)
        vad_model = load_silero_vad()

        # Read audio file
        wav = read_audio(str(audio_path))

        # Get speech timestamps
        speech_timestamps = get_speech_timestamps(
            wav,
            vad_model,
            min_speech_duration_ms=min_speech_duration_ms,
            min_silence_duration_ms=min_silence_duration_ms,
            return_seconds=True  # Return timestamps in seconds instead of samples
        )

        print(f"Detected {len(speech_timestamps)} speech segments")

        # Convert to our format
        segments = []
        for ts in speech_timestamps:
            segments.append({
                'start': ts['start'],
                'end': ts['end']
            })

        return segments

    except ImportError:
        raise RuntimeError(
            "Silero VAD not found. Please install with: pip install silero-vad"
        )
    except Exception as e:
        raise RuntimeError(f"VAD failed: {e}")


def transcribe_with_vad(transcriber, audio_path, vad_segments, debug=False):
    """Transcribe audio segments detected by VAD.

    Args:
        transcriber: WhisperTranscriber instance
        audio_path: Path to audio file
        vad_segments: List of speech segments from VAD
        debug: Print diagnostic information

    Returns:
        Combined transcription result in Whisper format
    """
    # Ensure model is loaded
    transcriber.load_model()

    print(f"Transcribing {len(vad_segments)} speech segments...")

    # Load full audio and convert to 16kHz mono
    audio = AudioSegment.from_wav(str(audio_path))
    audio = audio.set_frame_rate(16000).set_channels(1)

    all_chunks = []

    for i, segment in enumerate(vad_segments, 1):
        start_ms = int(segment['start'] * 1000)
        end_ms = int(segment['end'] * 1000)
        duration = segment['end'] - segment['start']

        if debug:
            print(f"  Segment {i}/{len(vad_segments)}: {segment['start']:.2f}s -> {segment['end']:.2f}s ({duration:.2f}s)")

        # Extract segment
        segment_audio = audio[start_ms:end_ms]

        # Convert to numpy array (bypasses torchcodec FFmpeg issues)
        samples = np.array(segment_audio.get_array_of_samples(), dtype=np.float32)
        samples = samples / 32768.0  # Normalize int16 to float32 [-1, 1]
        audio_input = {"array": samples, "sampling_rate": 16000}

        # Transcribe this segment (no chunking needed for VAD segments)
        # Note: VAD mode uses numpy array input for individual segments
        result = transcriber.pipe(audio_input)

        # Adjust timestamps to match position in original audio
        for chunk in result.get('chunks', []):
            if 'timestamp' in chunk:
                ts = chunk['timestamp']
                if isinstance(ts, (list, tuple)) and len(ts) >= 2:
                    # Add segment start time to relative timestamps
                    chunk['timestamp'] = (
                        ts[0] + segment['start'] if ts[0] is not None else segment['start'],
                        ts[1] + segment['start'] if ts[1] is not None else segment['end']
                    )

        all_chunks.extend(result.get('chunks', []))

    # Return in Whisper result format
    return {
        'text': ' '.join(chunk.get('text', '') for chunk in all_chunks),
        'chunks': all_chunks
    }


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


def create_ass(result, output_file="subtitles.ass", debug=False, timestamp_offset=0.0):
    """Create ASS subtitle file from transcription result.

    Uses pysubs2 library for proper ASS format handling.
    Maps speaker IDs to the Actor field for media player display.

    Args:
        result: Normalized transcription result with chunks and optional speaker_ids
        output_file: Path to output ASS file
        debug: If True, print diagnostic info about timestamps
        timestamp_offset: Offset in seconds to add to all timestamps
    """
    import pysubs2

    subs = pysubs2.SSAFile()

    # Set up default style
    default_style = pysubs2.SSAStyle()
    default_style.fontname = "Arial"
    default_style.fontsize = 20
    subs.styles["Default"] = default_style

    # Create styles for each speaker with different colors for visual differentiation
    if result.get('has_speakers'):
        # Define colors for different speakers (in ASS &HAABBGGRR format)
        speaker_colors = [
            pysubs2.Color(255, 255, 255, 0),    # White
            pysubs2.Color(255, 255, 0, 0),      # Cyan
            pysubs2.Color(255, 0, 255, 0),      # Magenta
            pysubs2.Color(0, 255, 255, 0),      # Yellow
            pysubs2.Color(0, 128, 255, 0),      # Orange
            pysubs2.Color(128, 255, 128, 0),    # Light green
        ]

        for i, speaker_id in enumerate(result.get('speaker_ids', [])):
            style = pysubs2.SSAStyle()
            style.fontname = "Arial"
            style.fontsize = 20
            style.primarycolor = speaker_colors[i % len(speaker_colors)]
            subs.styles[speaker_id] = style

    if debug:
        print(f"\n=== Timestamp Analysis ===")
        print(f"Total chunks: {len(result['chunks'])}")
        if result.get('has_speakers'):
            print(f"Speakers: {result['speaker_ids']}")

    prev_end = 0
    for i, chunk in enumerate(result['chunks'], 1):
        timestamp = chunk.get('timestamp', (None, None))
        if isinstance(timestamp, (list, tuple)) and len(timestamp) >= 2:
            start = timestamp[0] if timestamp[0] is not None else 0
            end = timestamp[1] if timestamp[1] is not None else start + 2
        else:
            start = 0
            end = 2

        text = chunk.get('text', '').strip()
        speaker_id = chunk.get('speaker_id', '')

        # Apply timestamp offset
        start = start + timestamp_offset
        end = end + timestamp_offset

        duration = end - start
        gap = start - prev_end if prev_end else 0

        if debug and i <= 20:
            speaker_str = f" [{speaker_id}]" if speaker_id else ""
            gap_str = f" (gap: {gap:.1f}s)" if gap > 1.0 else ""
            print(f"#{i:3d} | {start:7.2f}s -> {end:7.2f}s ({duration:5.2f}s){gap_str}{speaker_str} | {text[:40]}")

        # Create ASS event
        # pysubs2.make_time takes milliseconds
        event = pysubs2.SSAEvent(
            start=int(start * 1000),
            end=int(end * 1000),
            text=text,
            name=speaker_id,  # This is the Actor field
            style=speaker_id if result.get('has_speakers') and speaker_id in subs.styles else 'Default'
        )
        subs.events.append(event)

        prev_end = end

    if debug:
        print(f"=== End Analysis ===\n")

    subs.save(str(output_file))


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
        help="Output file path (default: output/subtitles.ass)",
        default="output/subtitles.ass"
    )
    parser.add_argument(
        "--format",
        choices=["srt", "ass"],
        default="ass",
        help="Output subtitle format (default: ass)"
    )
    parser.add_argument(
        "--punctuation",
        action="store_true",
        help="Add punctuation to transcription output (commas, periods, question marks)"
    )
    parser.add_argument(
        "--min-speakers",
        type=int,
        default=None,
        help="Minimum number of speakers for diarization"
    )
    parser.add_argument(
        "--max-speakers",
        type=int,
        default=None,
        help="Maximum number of speakers for diarization"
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
        default=45,
        help="Audio chunk length in seconds (default: 45, optimized for timestamp accuracy)"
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
    parser.add_argument(
        "--use-vad",
        action="store_true",
        help="Use Silero VAD to detect speech segments before transcription (may conflict with diarization)"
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

        # Warn if VAD is used - it's incompatible with v2.2 diarization
        if args.use_vad:
            print("NOTE: VAD mode processes audio in segments and bypasses v2.2's diarization.")
            print("      Speaker detection will NOT work in VAD mode.")
            print("      Use without --use-vad for speaker diarization.")

        # Use VAD-based segmentation if requested
        if args.use_vad:
            try:
                vad_segments = detect_speech_segments(final_audio_path)
                if vad_segments:
                    print(f"VAD detected {len(vad_segments)} speech segments")
                    if args.debug:
                        # Show first few segments for verification
                        for i, seg in enumerate(vad_segments[:5]):
                            print(f"  Segment {i+1}: {seg['start']:.2f}s -> {seg['end']:.2f}s ({seg['end']-seg['start']:.2f}s)")
                        if len(vad_segments) > 5:
                            print(f"  ... and {len(vad_segments) - 5} more segments")
                    # Note: VAD mode doesn't support diarization parameters
                    result = transcribe_with_vad(transcriber, final_audio_path, vad_segments, debug=args.debug)
                else:
                    print("Warning: No speech detected by VAD, falling back to standard transcription")
                    result = transcriber.transcribe(
                        final_audio_path,
                        chunk_length=args.chunk_length,
                        add_punctuation=args.punctuation,
                        min_speakers=args.min_speakers,
                        max_speakers=args.max_speakers
                    )
            except Exception as e:
                print(f"Warning: VAD failed, falling back to standard transcription: {e}")
                result = transcriber.transcribe(
                    final_audio_path,
                    chunk_length=args.chunk_length,
                    add_punctuation=args.punctuation,
                    min_speakers=args.min_speakers,
                    max_speakers=args.max_speakers
                )
        else:
            # Standard transcription with v2.2 features
            if args.debug:
                print(f"Using chunk_length={args.chunk_length}s")
                if args.punctuation:
                    print("Punctuation enabled")
                if args.min_speakers or args.max_speakers:
                    print(f"Speaker constraints: min={args.min_speakers}, max={args.max_speakers}")

            print("Transcribing audio (this may take a while)...")
            try:
                result = transcriber.transcribe(
                    final_audio_path,
                    chunk_length=args.chunk_length,
                    add_punctuation=args.punctuation,
                    min_speakers=args.min_speakers,
                    max_speakers=args.max_speakers
                )
            except Exception as e:
                import traceback
                print(f"Transcription error details:")
                traceback.print_exc()
                raise

        # Normalize result to unified format (handles v2.2 speaker-organized output)
        normalized_result = normalize_transcription_result(result, debug=args.debug)

        # Determine output path and format
        output_path = Path(args.output)
        output_format = args.format

        # Ensure extension matches format
        if output_format == "ass" and output_path.suffix.lower() != ".ass":
            output_path = output_path.with_suffix(".ass")
        elif output_format == "srt" and output_path.suffix.lower() != ".srt":
            output_path = output_path.with_suffix(".srt")

        # Create output directory if needed
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Combine skip_start and timestamp_offset
        total_offset = args.skip_start + args.timestamp_offset

        # Generate subtitle file in requested format
        if output_format == "ass":
            create_ass(normalized_result, output_path, debug=args.debug, timestamp_offset=total_offset)
        else:
            create_srt(normalized_result, output_path, debug=args.debug, timestamp_offset=total_offset)

        print(f"Subtitles created successfully: {output_path}")
        if normalized_result.get('has_speakers'):
            print(f"Speakers detected: {', '.join(normalized_result['speaker_ids'])}")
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