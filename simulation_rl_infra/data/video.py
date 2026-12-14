"""H.264 episode video synchronized to recorded physics steps."""
from fractions import Fraction


def write_timestamped_mp4(path, images, ticks, dt, stride):
    """Encode one RGB image per physics tick in the supplied sampling sequence."""
    import av

    # The last partial sampling interval has its original duration, including for interrupted episodes.
    # Assign one physics tick of display time to the final measured frame.
    clock = Fraction(float(dt)).limit_denominator(1_000_000)
    durations = dict(zip(ticks, [b - a for a, b in zip(ticks, ticks[1:])] + [1]))
    with av.open(str(path), mode="w", format="mp4", options={"movflags": "+faststart"}) as out:
        stream = out.add_stream("libx264", rate=1 / (clock * stride))
        stream.time_base = stream.codec_context.time_base = clock
        stream.pix_fmt = "yuv420p"
        stream.options = {"preset": "veryfast", "crf": "18", "bf": "0", "tune": "zerolatency"}

        def mux(packets):
            for packet in packets:
                packet.duration = durations[packet.pts]
                out.mux(packet)

        for i, (image, tick) in enumerate(zip(images, ticks, strict=True)):
            if i == 0:
                stream.width, stream.height = image.size
            frame = av.VideoFrame.from_image(image)
            frame.pts, frame.time_base = tick, clock
            mux(stream.encode(frame))
        mux(stream.encode())
