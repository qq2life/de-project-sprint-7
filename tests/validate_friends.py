
from pyspark.sql import functions as F
from pyspark.sql.window import Window

from geo_utils import prepare_messages, haversine
from friends_mart import (
    get_subscriptions,
    get_existing_contacts
)


def validate_friends(events, friends, date, cities):

    event_time = F.coalesce(
        F.to_timestamp("event.message_ts"),
        F.to_timestamp("event.datetime")
    )

    events = events.filter(
        event_time.isNull()
        | (F.to_date(event_time) <= F.lit(date).cast("date"))
    )

    pairs = friends.select(
        "user_left", "user_right"
    ).distinct()

    assert pairs.count() > 0

    # Проверка отсутствия предыдущей переписки
    contacts = get_existing_contacts(events)

    assert pairs.join(
        contacts,
        ["user_left", "user_right"],
        "inner"
    ).count() == 0

    print("Предыдущая переписка: OK")

    # Проверка общих каналов
    ids = pairs.select(
        F.col("user_left").alias("user_id")
    ).union(
        pairs.select(
            F.col("user_right").alias("user_id")
        )
    ).distinct()

    subscriptions = get_subscriptions(
        events.join(
            F.broadcast(ids),
            F.coalesce(
                F.col("event.subscription_user").cast("long"),
                F.col("event.user").cast("long")
            ) == ids.user_id,
            "left_semi"
        )
    ).persist()

    try:
        left_channels = subscriptions.select(
            F.col("user_id").alias("user_left"),
            "channel_id"
        )

        right_channels = subscriptions.select(
            F.col("user_id").alias("user_right"),
            "channel_id"
        )

        common = (
            pairs.join(left_channels, "user_left")
            .join(
                right_channels,
                ["user_right", "channel_id"]
            )
            .select("user_left", "user_right")
            .distinct()
        )

        assert pairs.join(
            common,
            ["user_left", "user_right"],
            "left_anti"
        ).count() == 0

        print("Общие каналы: OK")

    finally:
        subscriptions.unpersist()

    # Проверка расстояния
    from geo_utils import assign_city

    window = Window.partitionBy("user_id").orderBy(
        F.col("event_ts").desc(),
        F.col("message_id").desc(),
        F.col("zone_id").desc(),
        F.col("lat").desc(),
        F.col("lon").desc()
    )

    geo = assign_city(
        prepare_messages(events).join(
            F.broadcast(ids), "user_id", "inner"
        ),
        cities
    )

    locations = (
        geo
        .withColumn("rn", F.row_number().over(window))
        .filter(F.col("rn") == 1)
        .select("user_id", "lat", "lon")
    )

    left = locations.select(
        F.col("user_id").alias("user_left"),
        F.col("lat").alias("lat_left"),
        F.col("lon").alias("lon_left")
    )

    right = locations.select(
        F.col("user_id").alias("user_right"),
        F.col("lat").alias("lat_right"),
        F.col("lon").alias("lon_right")
    )

    distances = (
        pairs.join(left, "user_left", "left")
        .join(right, "user_right", "left")
        .withColumn(
            "distance_km",
            haversine(
                F.col("lat_left"),
                F.col("lon_left"),
                F.col("lat_right"),
                F.col("lon_right")
            )
        )
    )

    assert distances.filter(
        F.col("lat_left").isNull()
        | F.col("lat_right").isNull()
        | F.col("lon_left").isNull()
        | F.col("lon_right").isNull()
        | F.col("distance_km").isNull()
        | (F.col("distance_km") > 1)
    ).count() == 0

    distances.agg(
        F.min("distance_km").alias("min_distance_km"),
        F.max("distance_km").alias("max_distance_km")
    ).show()

    print("Расстояние до 1 км: OK")
    print("Все проверки бизнес-логики пройдены")
