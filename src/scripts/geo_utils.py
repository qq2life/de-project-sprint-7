
from pyspark.sql import functions as F
from pyspark.sql.window import Window


CITY_TIMEZONES = {
    1: "Australia/Sydney",
    2: "Australia/Melbourne",
    3: "Australia/Brisbane",
    4: "Australia/Perth",
    5: "Australia/Adelaide",
    6: "Australia/Brisbane",
    7: "Australia/Melbourne",
    8: "Australia/Sydney",
    9: "Australia/Sydney",
    10: "Australia/Sydney",
    11: "Australia/Melbourne",
    12: "Australia/Hobart",
    13: "Australia/Brisbane",
    14: "Australia/Brisbane",
    15: "Australia/Brisbane",
    16: "Australia/Brisbane",
    17: "Australia/Darwin",
    18: "Australia/Melbourne",
    19: "Australia/Melbourne",
    20: "Australia/Hobart",
    21: "Australia/Brisbane",
    22: "Australia/Brisbane",
    23: "Australia/Sydney",
    24: "Australia/Perth"
}


def read_cities(spark, path):
    """Чтение справочника городов."""

    cities = (
        spark.read
        .option("header", True)
        .option("sep", ";")
        .csv(path)
        .select(
            F.col("id").cast("int").alias("zone_id"),
            F.col("city"),
            F.regexp_replace("lat", ",", ".")
             .cast("double").alias("city_lat"),
            F.regexp_replace("lng", ",", ".")
             .cast("double").alias("city_lon")
        )
    )

    timezone_map = F.create_map(*[
        F.lit(value)
        for pair in CITY_TIMEZONES.items()
        for value in pair
    ])

    return cities.withColumn(
        "timezone",
        timezone_map[F.col("zone_id")]
    )


def haversine(lat1, lon1, lat2, lon2):
    """Расстояние между координатами в километрах."""

    lat1 = F.radians(lat1)
    lon1 = F.radians(lon1)
    lat2 = F.radians(lat2)
    lon2 = F.radians(lon2)

    a = (
        F.pow(F.sin((lat2 - lat1) / 2), 2)
        + F.cos(lat1)
        * F.cos(lat2)
        * F.pow(F.sin((lon2 - lon1) / 2), 2)
    )

    a = F.least(F.lit(1.0), F.greatest(F.lit(0.0), a))

    return 2 * 6371 * F.asin(F.sqrt(a))


def prepare_messages(events):
    """Подготовка исходящих сообщений с координатами."""

    return (
        events
        .filter(F.col("event_type") == "message")
        .select(
            F.col("event.message_id").alias("message_id"),
            F.col("event.message_from").alias("user_id"),
            F.col("event.message_to").alias("message_to"),
            F.col("event.message_channel_to").alias("channel_id"),
            F.coalesce(
                F.to_timestamp("event.message_ts"),
                F.to_timestamp("event.datetime")
            ).alias("event_ts"),
            F.col("lat"),
            F.col("lon")
        )
        .filter(
            F.col("user_id").isNotNull()
            & F.col("event_ts").isNotNull()
            & F.col("lat").between(-90, 90)
            & F.col("lon").between(-180, 180)
        )
    )


def _assign_city(messages, cities):
    """Определение ближайшего города для сообщения."""

    messages = messages.withColumn(
        "_geo_row_id",
        F.monotonically_increasing_id()
    )

    distances = (
        messages
        .crossJoin(F.broadcast(cities))
        .withColumn(
            "distance_km",
            haversine(
                F.col("lat"),
                F.col("lon"),
                F.col("city_lat"),
                F.col("city_lon")
            )
        )
    )

    window = (
        Window.partitionBy("_geo_row_id")
        .orderBy("distance_km", "zone_id")
    )

    return (
        distances
        .withColumn("_rank", F.row_number().over(window))
        .filter(F.col("_rank") == 1)
        .drop("_rank", "_geo_row_id")
    )


# CANONICAL_GEO_MESSAGES

def assign_city(messages, cities):
    """Географическая разметка и разрешение конфликтов."""

    geo = _assign_city(messages, cities)

    window = (
        Window.partitionBy(
            "user_id",
            "message_id",
            "event_ts"
        )
        .orderBy(
            F.col("zone_id").desc(),
            F.col("lat").desc(),
            F.col("lon").desc()
        )
    )

    return (
        geo
        .withColumn(
            "_canonical_rank",
            F.row_number().over(window)
        )
        .filter(
            F.col("message_id").isNull()
            | (F.col("_canonical_rank") == 1)
        )
        .drop("_canonical_rank")
    )
