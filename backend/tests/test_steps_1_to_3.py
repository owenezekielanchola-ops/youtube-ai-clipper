import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from schemas import (  # noqa: E402
    CaptionItem,
    CaptionStyle,
    ClipItem,
    DrawingPoint,
    ProjectState,
    SourceVideo,
    SplitScreenLayout,
    TracksState,
    VideoCropRect,
    WordTimestamp,
    WorkspaceState,
)
from services.ass_subtitles import generate_ass_subtitles, wrap_caption_text  # noqa: E402
from services.canvas_geometry import (  # noqa: E402
    resolve_canvas_dimensions,
    transform_drawing_points,
)
from services.ffmpeg_render import _build_vf_filter  # noqa: E402
from services.youtube_ingest import (  # noqa: E402
    _ensure_mp4_file,
    probe_media_dimensions,
)


def _make_sample_project(
    ratio: str = "9:16",
    style: CaptionStyle | None = None,
    captions: list[CaptionItem] | None = None,
) -> ProjectState:
    return ProjectState(
        projectId="proj_test123",
        projectName="Regression Test",
        youtubeUrl="https://youtube.com/watch?v=test",
        sourceVideo=SourceVideo(
            videoUrl="http://localhost:8000/media/downloads/proj_test123.mp4",
            title="Test Video",
            thumbnail="",
            originalDuration=10.0,
            width=1920,
            height=1080,
        ),
        workspaceState=WorkspaceState(targetAspectRatio=ratio),
        tracks=TracksState(
            clips=[
                ClipItem(
                    id="clip_1",
                    title="Clip 1",
                    sourceStart=0.0,
                    sourceEnd=5.0,
                    timelineStart=0.0,
                    duration=5.0,
                )
            ],
            captions=captions or [],
        ),
        captionStyle=style or CaptionStyle(),
    )


class Step1IngestRegressionTests(unittest.TestCase):
    def test_ensure_mp4_file_same_path_uses_temp_file_and_atomically_replaces(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            target = Path(tmpdir) / "_seg_proj123_0.mp4"
            target.write_bytes(b"original-mp4-bytes")

            observed_cmds: list[list[str]] = []

            def fake_run(cmd, **kwargs):
                observed_cmds.append(list(cmd))
                out_path = Path(cmd[-1])
                self.assertNotEqual(out_path.resolve(), target.resolve())
                self.assertIn(".tmp.mp4", out_path.name)
                out_path.write_bytes(b"reencoded-mp4-bytes")
                return mock.Mock(returncode=0, stderr="")

            with mock.patch("services.youtube_ingest.subprocess.run", side_effect=fake_run):
                _ensure_mp4_file(target, target, "ffmpeg", force_reencode=True)

            self.assertEqual(len(observed_cmds), 1)
            self.assertEqual(target.read_bytes(), b"reencoded-mp4-bytes")
            self.assertEqual(list(Path(tmpdir).glob("*.tmp.mp4")), [])

    def test_ensure_mp4_file_failure_cleans_temp_and_surfaces_stderr(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            target = Path(tmpdir) / "_seg_proj123_0.mp4"
            target.write_bytes(b"original-mp4-bytes")

            def fake_fail(cmd, **kwargs):
                out_path = Path(cmd[-1])
                out_path.write_bytes(b"partial")
                return mock.Mock(
                    returncode=4294967274,
                    stderr="Error opening output file: Invalid argument",
                )

            with mock.patch("services.youtube_ingest.subprocess.run", side_effect=fake_fail):
                with self.assertRaises(RuntimeError) as ctx:
                    _ensure_mp4_file(target, target, "ffmpeg", force_reencode=True)

            self.assertIn("Invalid argument", str(ctx.exception))
            self.assertEqual(target.read_bytes(), b"original-mp4-bytes")
            self.assertEqual(list(Path(tmpdir).glob("*.tmp.mp4")), [])

    def test_probe_media_dimensions_ffprobe_and_ffmpeg_fallback(self) -> None:
        fake_path = Path(__file__)
        ffprobe_json = json.dumps({"streams": [{"width": 1920, "height": 1080}]})
        with mock.patch("services.youtube_ingest._find_ffprobe", return_value="ffprobe"):
            with mock.patch(
                "services.youtube_ingest.subprocess.run",
                return_value=mock.Mock(returncode=0, stdout=ffprobe_json, stderr=""),
            ):
                self.assertEqual(probe_media_dimensions(fake_path, "ffmpeg"), (1920, 1080))

        ffmpeg_stderr = "  Stream #0:0(und): Video: h264 (High), yuv420p, 1280x720 [SAR 1:1], 30 fps"
        with mock.patch("services.youtube_ingest._find_ffprobe", return_value=None):
            with mock.patch(
                "services.youtube_ingest.subprocess.run",
                return_value=mock.Mock(returncode=1, stdout="", stderr=ffmpeg_stderr),
            ):
                self.assertEqual(probe_media_dimensions(fake_path, "ffmpeg"), (1280, 720))


class Step2CanvasAndRenderTests(unittest.TestCase):
    def test_resolve_canvas_dimensions(self) -> None:
        self.assertEqual(resolve_canvas_dimensions("9:16"), (1080, 1920))
        self.assertEqual(resolve_canvas_dimensions("1:1"), (1080, 1080))
        self.assertEqual(resolve_canvas_dimensions("16:9"), (1920, 1080))

    def test_transform_drawing_points_across_aspect_ratio_and_crop(self) -> None:
        # Center of 16:9 canvas is center of 16:9 source (0.5, 0.5)
        pts = [DrawingPoint(x=0.5, y=0.5)]
        out_9_16 = transform_drawing_points(
            pts,
            prev_aspect="16:9",
            next_aspect="9:16",
            source_width=1920,
            source_height=1080,
        )
        self.assertAlmostEqual(out_9_16[0].x, 0.5, places=3)
        self.assertAlmostEqual(out_9_16[0].y, 0.5, places=3)

        # Point at (0.25, 0.5) on 16:9 should stay anchored to x=0.25 of source when cropped to left half [0..0.5]
        crop_left = VideoCropRect(x=0.0, y=0.0, w=0.5, h=1.0, fitMode="contain")
        out_cropped = transform_drawing_points(
            [DrawingPoint(x=0.25, y=0.5)],
            prev_aspect="16:9",
            next_aspect="16:9",
            source_width=1920,
            source_height=1080,
            prev_crop=None,
            next_crop=crop_left,
        )
        self.assertAlmostEqual(out_cropped[0].x, 0.5, places=3)
        self.assertAlmostEqual(out_cropped[0].y, 0.5, places=3)

    def test_build_vf_filter_fill_crop_split_screen_and_timed_crops(self) -> None:
        work_dir = Path(tempfile.gettempdir())
        # Fill-crop uses cover scaling + crop
        vf_cover = _build_vf_filter(
            "9:16",
            None,
            work_dir,
            crop=VideoCropRect(x=0.1, y=0.0, w=0.5, h=1.0, fitMode="cover"),
        )
        self.assertIn("force_original_aspect_ratio=increase", vf_cover)
        self.assertIn("crop=1080:1920", vf_cover)

        # Split-screen uses vstack=inputs=2
        split = SplitScreenLayout(
            enabled=True,
            topRatio=0.5,
            topCrop=VideoCropRect(x=0.0, y=0.0, w=0.5, h=1.0, fitMode="cover"),
            bottomCrop=VideoCropRect(x=0.5, y=0.0, w=0.5, h=1.0, fitMode="cover"),
        )
        vf_split = _build_vf_filter("9:16", None, work_dir, split_screen=split)
        self.assertIn("vstack=inputs=2", vf_split)
        self.assertTrue(vf_split.startswith("split[_sp_in_t][_sp_in_b];"))
        self.assertTrue(vf_split.endswith("setsar=1"))

        # Multiple timed crops produce chained overlays
        timed = [
            VideoCropRect(x=0.0, y=0.0, w=0.4, h=0.4, start=1.0, end=2.0),
            VideoCropRect(x=0.6, y=0.0, w=0.4, h=0.4, start=3.0, end=4.0),
        ]
        vf_timed = _build_vf_filter("9:16", None, work_dir, timed_crops=timed)
        self.assertIn("split=3[_s_base][_s_ov0][_s_ov1]", vf_timed)
        self.assertIn("between(t,1.000,2.000)", vf_timed)
        self.assertIn("between(t,3.000,4.000)", vf_timed)


class Step3AssSubtitlesTests(unittest.TestCase):
    def test_ass_resolution_headers_safe_zone_wrapping_and_custom_pos(self) -> None:
        cap = CaptionItem(
            id="cap_1",
            start=0.5,
            end=3.5,
            text="One two three four five six seven",
            words=[
                WordTimestamp(word=w, start=0.5 + i * 0.3, end=0.75 + i * 0.3)
                for i, w in enumerate(["One", "two", "three", "four", "five", "six", "seven"])
            ],
        )
        style = CaptionStyle(
            preset="karaoke",
            fontSize=28,
            posX=0.25,
            posY=0.75,
            maxWordsPerLine=3,
        )
        project = _make_sample_project(ratio="16:9", style=style, captions=[cap])

        with tempfile.TemporaryDirectory() as tmpdir:
            ass_file = Path(tmpdir) / "out.ass"
            generate_ass_subtitles(project, ass_file)
            content = ass_file.read_text(encoding="utf-8")

        self.assertIn("PlayResX: 1920", content)
        self.assertIn("PlayResY: 1080", content)
        self.assertIn("LayoutResX: 1920", content)
        self.assertIn("LayoutResY: 1080", content)
        # 8% of 1920 = 154 horizontal safe margins in Default style
        self.assertIn(",154,154,", content)
        # Custom pos (0.25 * 1920 = 480, 0.75 * 1080 = 810)
        self.assertIn(r"{\an5\pos(480,810)}", content)
        # Line wrapping at 3 words/line via \N
        dialogue_lines = [line for line in content.splitlines() if line.startswith("Dialogue: 0,")]
        self.assertEqual(len(dialogue_lines), 1)
        self.assertGreaterEqual(dialogue_lines[0].count("\\N"), 2)

    def test_wrap_caption_text_respects_word_limit(self) -> None:
        lines = wrap_caption_text("This is a longer subtitle sentence for testing", 4)
        self.assertEqual(
            lines,
            ["This is a longer", "subtitle sentence for testing"],
        )


if __name__ == "__main__":
    unittest.main()
