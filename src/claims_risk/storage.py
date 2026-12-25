import os
from abc import ABC, abstractmethod
from pathlib import Path

import pyspark
from pyspark.sql import SparkSession

from claims_risk.config import Settings


class LakeClient(ABC):
    @abstractmethod
    def write_parquet(self, df, relpath: str, partition_cols: list | None = None, mode: str = "overwrite"):
        pass

    @abstractmethod
    def read_parquet(self, relpath: str):
        pass

    @abstractmethod
    def abfss_uri(self, relpath: str) -> str:
        pass

    @abstractmethod
    def exists(self, relpath: str) -> bool:
        pass

    def files(self, relpath: str) -> list[tuple[str, int]]:
        """Path and size of every file below a folder. Uses Spark's file system, so it works for both lakes."""
        spark = SparkSession.builder.getOrCreate()
        path = spark._jvm.org.apache.hadoop.fs.Path(self.abfss_uri(relpath))
        listing = path.getFileSystem(spark._jsc.hadoopConfiguration()).listFiles(path, True)
        found = []
        while listing.hasNext():
            status = listing.next()
            found.append((status.getPath().toString(), status.getLen()))
        return found


class LocalLakeClient(LakeClient):
    def __init__(self, root: str = "./data/lake"):
        self.root = Path(root).absolute()
        self.root.mkdir(parents=True, exist_ok=True)

    def _full_path(self, relpath: str) -> str:
        return str(self.root / relpath.lstrip("/"))

    def write_parquet(self, df, relpath: str, partition_cols: list | None = None, mode: str = "overwrite"):
        path = self._full_path(relpath)
        writer = df.write.mode(mode)
        if partition_cols:
            writer.partitionBy(partition_cols).parquet(path)
        else:
            writer.parquet(path)

    def read_parquet(self, relpath: str):
        spark = SparkSession.builder.getOrCreate()
        path = self._full_path(relpath)
        return spark.read.parquet(path)

    def abfss_uri(self, relpath: str) -> str:
        path = relpath.lstrip("/")
        return f"file://{self.root}/{path}"

    def exists(self, relpath: str) -> bool:
        path = Path(self._full_path(relpath))
        return path.exists()


class AzureLakeClient(LakeClient):
    def __init__(self, account_name: str, container_name: str):
        self.account_name = account_name
        self.container_name = container_name

    def write_parquet(self, df, relpath: str, partition_cols: list | None = None, mode: str = "overwrite"):
        uri = self.abfss_uri(relpath)
        writer = df.write.mode(mode)
        if partition_cols:
            writer.partitionBy(partition_cols).parquet(uri)
        else:
            writer.parquet(uri)

    def read_parquet(self, relpath: str):
        spark = SparkSession.builder.getOrCreate()
        uri = self.abfss_uri(relpath)
        return spark.read.parquet(uri)

    def abfss_uri(self, relpath: str) -> str:
        path = relpath.lstrip("/")
        return f"abfss://{self.container_name}@{self.account_name}.dfs.core.windows.net/{path}"

    def exists(self, relpath: str) -> bool:
        spark = SparkSession.builder.getOrCreate()
        path = spark._jvm.org.apache.hadoop.fs.Path(self.abfss_uri(relpath))
        return path.getFileSystem(spark._jsc.hadoopConfiguration()).exists(path)


def get_lake_client(settings: Settings | None = None) -> LakeClient:
    if settings is None:
        settings = Settings()
    if settings.storage_mode.lower() == "azure":
        return AzureLakeClient(settings.azure_storage_account, settings.azure_container)
    else:
        return LocalLakeClient(settings.lake_root)


def hadoop_version() -> str:
    """Version of the Hadoop client that ships with this PySpark."""
    jar = next((Path(pyspark.__file__).parent / "jars").glob("hadoop-client-api-*.jar"))
    return jar.stem.removeprefix("hadoop-client-api-")


def get_spark(app: str, options: dict[str, str]) -> tuple[SparkSession, bool]:
    """Return a session and whether it is ours to stop. On Databricks the cluster already has one."""
    active = SparkSession.getActiveSession()
    if active is not None:
        return active, False
    builder = SparkSession.builder.appName(app)
    account, key = os.getenv("AZURE_STORAGE_ACCOUNT"), os.getenv("AZURE_STORAGE_KEY")
    if os.getenv("STORAGE_MODE", "local").lower() == "azure" and key:
        # Outside Azure, Spark needs the abfss:// driver in the version of its own Hadoop, and a key.
        options = options | {
            "spark.jars.packages": f"org.apache.hadoop:hadoop-azure:{hadoop_version()}",
            f"spark.hadoop.fs.azure.account.key.{account}.dfs.core.windows.net": key,
        }
    for key, value in options.items():
        builder = builder.config(key, value)
    return builder.getOrCreate(), True
