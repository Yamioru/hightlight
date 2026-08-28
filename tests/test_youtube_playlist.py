from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from highlight.yt_upload import add_to_highlights_playlist


class YouTubePlaylistTests(unittest.TestCase):
    def test_adds_video_to_named_highlights_playlist(self) -> None:
        yt = MagicMock()
        yt.playlists().list().execute.return_value = {
            "items": [
                {"id": "other", "snippet": {"title": "Прохождения"}},
                {"id": "highlights", "snippet": {"title": "Хайлайты"}},
            ]
        }
        yt.playlistItems().list().execute.return_value = {"items": []}
        yt.playlistItems().insert().execute.return_value = {}

        with patch("highlight.yt_upload.youtube_service", return_value=yt):
            result = add_to_highlights_playlist("video-1")

        self.assertEqual(result["id"], "highlights")
        body = yt.playlistItems().insert.call_args.kwargs["body"]
        self.assertEqual(body["snippet"]["playlistId"], "highlights")
        self.assertEqual(body["snippet"]["resourceId"]["videoId"], "video-1")

    def test_uses_only_playlist_and_does_not_add_duplicate(self) -> None:
        yt = MagicMock()
        yt.playlists().list().execute.return_value = {
            "items": [{"id": "sole", "snippet": {"title": "Лучшее со стримов"}}]
        }
        yt.playlistItems().list().execute.return_value = {"items": [{"id": "existing"}]}

        with patch("highlight.yt_upload.youtube_service", return_value=yt):
            result = add_to_highlights_playlist("video-2")

        self.assertEqual(result["id"], "sole")
        yt.playlistItems().insert.assert_not_called()


if __name__ == "__main__":
    unittest.main()
