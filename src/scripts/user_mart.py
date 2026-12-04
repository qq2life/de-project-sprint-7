
from pyspark.sql import functions as F
from pyspark.sql.window import Window


def build_user_mart(geo_messages):
    """Формирование аналитической витрины пользователей."""

    user_window = (
        Window.partitionBy("user_id")
        .orderBy(
            "event_ts",
            "message_id",
            "zone_id"
        )
    )

    cumulative_window = user_window.rowsBetween(
        Window.unboundedPreceding,
        Window.currentRow
    )

    # Определяем смену города
    journeys = (
        geo_messages
        .withColumn(
            "previous_city",
            F.lag("city").over(user_window)
        )
        .withColumn(
            "city_changed",
            F.when(
                F.col("previous_city").isNull()
                | (F.col("city") != F.col("previous_city")),
                1
            ).otherwise(0)
        )
        .withColumn(
            "visit_id",
            F.sum("city_changed").over(cumulative_window)
        )
    )

    # Формируем последовательности посещений
    visits = (
        journeys
        .groupBy("user_id", "visit_id", "city")
        .agg(
            F.min("event_ts").alias("visit_start"),
            F.max("event_ts").alias("visit_end")
        )
        .withColumn(
            "days_in_city",
            (
                F.col("visit_end").cast("long")
                - F.col("visit_start").cast("long")
            ) / 86400
        )
    )

    # Последнее посещение продолжительностью более 27 дней
    home_window = (
        Window.partitionBy("user_id")
        .orderBy(F.col("visit_id").desc())
    )

    home = (
        visits
        .filter(F.col("days_in_city") > 27)
        .withColumn(
            "rn",
            F.row_number().over(home_window)
        )
        .filter(F.col("rn") == 1)
        .select(
            "user_id",
            F.col("city").alias("home_city")
        )
    )

    # Количество и последовательность посещений
    travel = (
        visits
        .groupBy("user_id")
        .agg(
            F.count("*").alias("travel_count"),
            F.sort_array(
                F.collect_list(
                    F.struct("visit_id", "city")
                )
            ).alias("ordered_visits")
        )
        .withColumn(
            "travel_array",
            F.transform(
                "ordered_visits",
                lambda x: x["city"]
            )
        )
        .drop("ordered_visits")
    )

    # Последний известный город пользователя
    latest_window = (
        Window.partitionBy("user_id")
        .orderBy(
            F.col("event_ts").desc(),
            F.col("message_id").desc(),
            F.col("zone_id").desc()
        )
    )

    actual = (
        geo_messages
        .withColumn(
            "rn",
            F.row_number().over(latest_window)
        )
        .filter(F.col("rn") == 1)
        .withColumn(
            "local_time",
            F.from_utc_timestamp(
                F.col("event_ts"),
                F.col("timezone")
            )
        )
        .select(
            "user_id",
            F.col("city").alias("act_city"),
            "local_time"
        )
    )

    # Объединяем результаты
    return (
        actual
        .join(home, "user_id", "left")
        .join(travel, "user_id", "left")
        .select(
            "user_id",
            "act_city",
            "home_city",
            "travel_count",
            "travel_array",
            "local_time"
        )
    )


# JOB_ENTRYPOINT

import sys
import datetime

from pyspark.sql import SparkSession
from geo_utils import read_cities, prepare_messages, assign_city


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
        .appName(f"GeoUserMart-{date}-d{depth}")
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
            messages,
            cities
        ).persist()

        result = build_user_mart(geo_messages)

        result.write.parquet(
            f"{output_path}/date={date}",
            mode="overwrite"
        )

        geo_messages.unpersist()

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
