
import sys
import datetime

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window

from geo_utils import (
    read_cities,
    prepare_messages,
    assign_city,
    haversine
)


def get_subscriptions(events):
    """Получение подписок пользователей на каналы."""

    return (
        events
        .filter(F.col("event_type") == "subscription")
        .select(
            F.coalesce(F.col("event.subscription_user").cast("long"), F.col("event.user").cast("long"))
             .cast("long").alias("user_id"),
            F.col("event.subscription_channel")
             .alias("channel_id")
        )
        .dropna()
        .distinct()
    )


def get_existing_contacts(events):
    """Получение уникальных пар пользователей,
    которые ранее переписывались."""

    return (
        events
        .filter(F.col("event_type") == "message")
        .select(
            F.col("event.message_from").alias("sender"),
            F.col("event.message_to").alias("recipient")
        )
        .dropna()
        .filter(F.col("sender") != F.col("recipient"))
        .select(
            F.least("sender", "recipient").alias("user_left"),
            F.greatest("sender", "recipient").alias("user_right")
        )
        .distinct()
    )


def latest_locations(geo_messages):
    """Последние известные координаты пользователей."""

    window = (
        Window.partitionBy("user_id")
        .orderBy(
            F.col("event_ts").desc(),
            F.col("message_id").desc(),
            F.col("zone_id").desc(),
            F.col("lat").desc(),
            F.col("lon").desc()
        )
    )

    return (
        geo_messages
        .withColumn("rn", F.row_number().over(window))
        .filter(F.col("rn") == 1)
        .select(
            "user_id",
            "lat",
            "lon",
            "zone_id",
            "timezone"
        )
    )


def build_friends_mart(
    subscriptions,
    contacts,
    geo_messages
):
    """Формирование рекомендаций друзей."""

    locations = latest_locations(geo_messages)

    members = subscriptions.join(
        locations,
        "user_id",
        "inner"
    )

    left = members.alias("l")
    right = members.alias("r")

    # Пользователи одного канала без зеркальных дублей
    pairs = (
        left.join(
            right,
            (
                F.col("l.channel_id")
                == F.col("r.channel_id")
            )
            & (
                F.col("l.user_id")
                < F.col("r.user_id")
            )
            & (
                F.abs(F.col("l.lat") - F.col("r.lat"))
                <= 0.01
            ),
            "inner"
        )
        .select(
            F.col("l.user_id").alias("user_left"),
            F.col("r.user_id").alias("user_right"),
            F.col("l.lat").alias("lat_left"),
            F.col("l.lon").alias("lon_left"),
            F.col("r.lat").alias("lat_right"),
            F.col("r.lon").alias("lon_right"),
            F.col("l.zone_id").alias("zone_id"),
            F.col("l.timezone").alias("timezone")
        )
        .dropDuplicates(["user_left", "user_right"])
    )

    # Исключаем ранее переписывавшихся пользователей
    candidates = pairs.join(
        contacts,
        ["user_left", "user_right"],
        "left_anti"
    )

    # Проверяем фактическое расстояние
    candidates = (
        candidates
        .withColumn(
            "distance_km",
            haversine(
                F.col("lat_left"),
                F.col("lon_left"),
                F.col("lat_right"),
                F.col("lon_right")
            )
        )
        .filter(F.col("distance_km") <= 1.0)
    )

    return (
        candidates
        .withColumn(
            "processed_dttm",
            F.current_timestamp()
        )
        .withColumn(
            "local_time",
            F.from_utc_timestamp(
                F.col("processed_dttm"),
                F.col("timezone")
            )
        )
        .select(
            "user_left",
            "user_right",
            "processed_dttm",
            "zone_id",
            "local_time"
        )
    )


def main():
    date = sys.argv[1]
    depth = int(sys.argv[2])
    input_path = sys.argv[3].rstrip("/")
    cities_path = sys.argv[4]
    output_path = sys.argv[5].rstrip("/")

    if depth < 1:
        raise ValueError("Depth must be positive")

    spark = (
        SparkSession.builder
        .appName(f"GeoFriendsMart-{date}-d{depth}")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )

    try:
        dt = datetime.datetime.strptime(date, "%Y-%m-%d")

        paths = [
            f"{input_path}/date="
            + (dt - datetime.timedelta(days=i)).strftime("%Y-%m-%d")
            for i in range(depth)
        ]

        events = (
            spark.read
            .option("basePath", input_path)
            .parquet(*paths)
        )

        event_time = F.coalesce(
            F.to_timestamp("event.message_ts"),
            F.to_timestamp("event.datetime")
        )

        events = events.filter(
            event_time.isNull()
            | (F.to_date(event_time) <= F.lit(date).cast("date"))
        )

        cities = read_cities(spark, cities_path)

        messages = prepare_messages(events)

        geo_messages = assign_city(
            messages,
            cities
        ).persist()

        subscriptions = get_subscriptions(events)

        contacts = get_existing_contacts(events)

        result = build_friends_mart(
            subscriptions,
            contacts,
            geo_messages
        )

        result.write.parquet(
            f"{output_path}/date={date}",
            mode="overwrite"
        )

        geo_messages.unpersist()

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
