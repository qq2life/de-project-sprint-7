
from datetime import date, timedelta

import pendulum

from airflow import DAG
from airflow.models import Variable
from airflow.exceptions import AirflowSkipException
from airflow.operators.python import PythonOperator
from airflow.providers.apache.spark.operators.spark_submit import (
    SparkSubmitOperator
)


SCRIPTS = "/lessons/scripts"
INPUT_PATH = "/user/master/data/geo/events"
CITIES_PATH = "/user/master/data/geo/geo.csv"

FIRST_DATE = date(2022, 1, 1)
LAST_DATE = date(2022, 6, 21)


def prepare_config(**context):
    """Проверка и подготовка параметров расчёта."""

    conf = dict(context["dag_run"].conf or {})

    # Параметры ручного запуска
    run_type = context["dag_run"].run_type

    if getattr(run_type, "value", run_type) == "manual":
        conf.setdefault("date", "2022-05-31")
        conf.setdefault("depth", 30)
        conf.setdefault("target", "test")

    calculation_date = date.fromisoformat(
        conf.get("date", context["ds"])
    )

    if not FIRST_DATE <= calculation_date <= LAST_DATE:
        if "date" in conf:
            raise ValueError(
                "Дата находится за пределами исходных данных"
            )
        raise AirflowSkipException(
            "За указанную дату нет исходных данных"
        )

    available_depth = (
        calculation_date - FIRST_DATE
    ).days + 1

    depth = int(
        conf.get("depth", available_depth)
    )

    if not 1 <= depth <= available_depth:
        raise ValueError("Некорректная глубина расчёта")

    target = conf.get("target", "analytics")

    if target not in ("test", "analytics"):
        raise ValueError("Некорректная директория назначения")

    username = Variable.get("geo_hdfs_user")

    base_path = f"/user/{username}/data/geo_project"

    output_path = (
        f"{base_path}/test/airflow"
        if target == "test"
        else f"{base_path}/analytics"
    )

    return {
        "date": calculation_date.isoformat(),
        "depth": str(depth),
        "output_path": output_path
    }


default_args = {
    "owner": "student",
    "retries": 1,
    "retry_delay": timedelta(minutes=5)
}


with DAG(
    dag_id="geo_datalake_etl",
    description="Построение географических витрин Data Lake",
    start_date=pendulum.datetime(2022, 1, 1, tz="UTC"),
    schedule="@daily",
    catchup=False,
    max_active_runs=1,
    default_args=default_args,
    tags=["spark", "hdfs", "datalake", "geo"]
) as dag:

    config = PythonOperator(
        task_id="prepare_config",
        python_callable=prepare_config
    )

    def create_spark_task(mart_name):

        return SparkSubmitOperator(
            task_id=f"build_{mart_name}",
            application=f"{SCRIPTS}/{mart_name}.py",
            conn_id="yarn_spark",
            py_files=f"{SCRIPTS}/geo_utils.py",
            name=f"geo_{mart_name}",
            conf={
                "spark.sql.session.timeZone": "UTC",
                "spark.yarn.submit.waitAppCompletion": "true"
            },
            application_args=[
                "{{ ti.xcom_pull(task_ids='prepare_config')['date'] }}",
                "{{ ti.xcom_pull(task_ids='prepare_config')['depth'] }}",
                INPUT_PATH,
                CITIES_PATH,
                "{{ ti.xcom_pull(task_ids='prepare_config')['output_path'] }}"
                + f"/{mart_name}"
            ]
        )

    user_mart = create_spark_task("user_mart")
    zone_mart = create_spark_task("zone_mart")
    friends_mart = create_spark_task("friends_mart")

    config >> user_mart >> zone_mart >> friends_mart
