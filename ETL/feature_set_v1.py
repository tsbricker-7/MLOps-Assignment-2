from pyspark.sql import DataFrame as SparkDataFrame
from pyspark.sql.functions import col, when, lit
from pyspark import pipelines as dp

@dp.table(
    name="athlete_features_v1",
    comment="Athlete features V1: Core physical stats with 'is_female' derived feature and 'total_lift' label."
)

def create_features_v1() -> SparkDataFrame:
    """
    Creates Feature Set V1 from the cleaned Spark DataFrame, adding 'is_female'
    and selecting the final columns for the Feature Store.

    :param df_clean: The cleaned Spark DataFrame (output of data_clean_spark).
    :return: The Spark DataFrame containing Feature Set V1 (X and Y combined).
    """
    df_clean = spark.read.table("workspace.default.athletes_clean")
    # 1. Feature Engineering: Create 'is_female' column
    # Use when() to create a binary feature (1 if Female, 0 otherwise)
    df_v1 = df_clean.withColumn(
        'is_female',
        when(col('gender') == 'Female', lit(1)).otherwise(lit(0))
    )

    # 2. Select Final Feature Store Columns
    # We assume 'athlete_id' is the unique primary key (PK).
    df_features_v1 = df_v1.select(
        col("athlete_id"), # Renaming PK for consistency
        col('is_female'),
        col('age'),
        col('weight'),
        col('height'),
        col('total_lift')  
    )
    
    return df_features_v1