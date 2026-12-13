from src.data_gen import ROUTES, generate_booking_frame, generate_demand_frame


def test_demand_frame_shape_and_ranges():
    df = generate_demand_frame(start="2026-01-01", end="2026-03-31")
    assert len(df) > 1000
    assert set(df.route) == set(ROUTES)
    assert (df.passengers_booked >= 5).all()
    assert (df.load_factor <= 1.0).all()
    assert (df.avg_fare_bdt > 0).all()


def test_demand_holiday_peak():
    df = generate_demand_frame(start="2026-01-01", end="2026-12-31")
    holiday = df[df.is_holiday == 1].passengers_booked.mean()
    normal = df[df.is_holiday == 0].passengers_booked.mean()
    assert holiday > normal  # Eid/holiday windows lift demand


def test_booking_frame_no_show_rate():
    df = generate_booking_frame(n=20000)
    assert len(df) == 20000
    assert 0.03 < df.no_show.mean() < 0.25
    # Saver fares no-show more than business.
    saver = df[df.fare_class == "economy_saver"].no_show.mean()
    business = df[df.fare_class == "business"].no_show.mean()
    assert saver > business


def test_generation_is_seeded():
    a = generate_booking_frame(seed=1, n=500)
    b = generate_booking_frame(seed=1, n=500)
    assert a.equals(b)
