from system.router import route_input


def test_router_categories():
    assert route_input("photo.JPG") == "image"
    assert route_input("clip.mp4") == "video"
    assert route_input("speech.wav") == "audio"
    assert route_input("notes.pdf") == "document"
    assert route_input("webcam") == "webcam"
    assert route_input("archive.zip") == "unknown"
