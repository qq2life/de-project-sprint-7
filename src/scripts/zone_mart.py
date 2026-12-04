
import sys
import datetime

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window

from geo_utils import read_cities, prepare_messages, assign_city


def normalize_events(events):
    """Приведение событий к единой структуре."""

    return (
        events
        .filter(
            F.col("event_type").isin(
                "message",
                "reaction",
                "subscription"
            )
        )
        .select(
            F.col("event_type"),
            F.when(
                F.col("event_type") == "message",
                F.col("event.message_from")
            ).when(
                F.col("event_type") == "reaction",
                F.coalesce(F.col("event.reaction_from").cast("long"), F.col("event.user").cast("long"))
            ).when(
                F.col("event_type") == "subscription",
                F.coalesce(F.col("event.subscription_user").cast("long"), F.col("event.user").cast("long"))
            ).cast("long").alias("user_id"),

            F.when(
                F.col("event_type") == "message",
                F.coalesce(
                    F.to_timestamp("event.message_ts"),
                    F.to_timestamp("event.datetime")
                )
            ).otherwise(
                F.to_timestamp("event.datetime")
            ).alias("event_ts"),

            F.col("lat"),
            F.col("lon")
        )
        .filter(
            F.col("user_id").isNotNull()
            & F.col("event_ts").isNotNull()
        )
    )


def latest_user_zones(geo_messages):
    """Последняя известная географическая зона."""

    window = (
        Window.partitionBy("user_id")
        .orderBy(
            F.col("event_ts").desc(),
            F.col("message_id").desc(),
            F.col("zone_id").desc()
        )
    )

    return (
        geo_messages
        .withColumn("rn", F.row_number().over(window))
        .filter(F.col("rn") == 1)
        .select("user_id", "zone_id")
    )


def aggregate_zone_events(zone_events):
    """Недельные и месячные метрики."""

    event_types = {
        "message": "message",
        "reaction": "reaction",
        "subscription": "subscription",
        "registration": "user"
    }

    base = (
        zone_events
        .withColumn(
            "month",
            F.to_date(F.date_trunc("month", "event_ts"))
        )
        .withColumn(
            "week",
            F.to_date(F.date_trunc("week", "event_ts"))
        )
        .groupBy("month", "week", "zone_id")
        .agg(*[
            F.sum(
                F.when(F.col("event_type") == event, 1)
                .otherwise(0)
            ).alias(f"count_{name}")
            for event, name in event_types.items()
        ])
    )

    week_window = Window.partitionBy("week", "zone_id")
    month_window = Window.partitionBy("month", "zone_id")

    for name in event_types.values():
        base = (
            base
            .withColumn(
                f"week_{name}",
                F.sum(f"count_{name}").over(week_window)
            )
            .withColumn(
                f"month_{name}",
                F.sum(f"count_{name}").over(month_window)
            )
        )

    return base.select(
        "month",
        "week",
        "zone_id",
        "week_message",
        "week_reaction",
        "week_subscription",
        "week_user",
        "month_message",
        "month_reaction",
        "month_subscription",
        "month_user"
    )


def build_zone_mart(events, geo_messages, date):
    """Формирование витрины географических зон."""

    normalized = normalize_events(events).filter(
        F.to_date("event_ts") <= F.lit(date).cast("date")
    )

    latest_zones = latest_user_zones(geo_messages)

    valid_coordinates = F.coalesce(
        F.col("lat").between(-90, 90)
        & F.col("lon").between(-180, 180),
        F.lit(False)
    )

    # Сообщения с известными координатами
    message_events = geo_messages.select(
        "user_id",
        "event_ts",
        "zone_id"
    ).withColumn(
        "event_type",
        F.lit("message")
    )

    # Остальные события и сообщения без координат
    other_events = (
        normalized
        .filter(
            (F.col("event_type") != "message")
            | (~valid_coordinates)
        )
        .join(latest_zones, "user_id", "inner")
        .select(
            "user_id",
            "event_ts",
            "zone_id",
            "event_type"
        )
    )

    # Регистрации по первому известному сообщению
    registrations = (
        normalized
        .filter(F.col("event_type") == "message")
        .groupBy("user_id")
        .agg(F.min("event_ts").alias("event_ts"))
        .join(latest_zones, "user_id", "inner")
        .withColumn("event_type", F.lit("registration"))
        .select(
            "user_id",
            "event_ts",
            "zone_id",
            "event_type"
        )
    )

    all_events = (
        message_events
        .unionByName(other_events)
        .unionByName(registrations)
    )

    return aggregate_zone_events(all_events)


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
        .appName(f"GeoZoneMart-{date}-d{depth}")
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

        cities = read_cities(spark, cities_path)

        messages = prepare_messages(events).filter(
            F.to_date("event_ts") <= F.lit(date).cast("date")
        )

        geo_messages = assign_city(
            messages, cities
        ).persist()

        result = build_zone_mart(
            events,
            geo_messages,
            date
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
