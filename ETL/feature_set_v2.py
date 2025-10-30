from pyspark.sql import DataFrame as SparkDataFrame
from pyspark.sql.functions import col, split, trim, when, lit
from pyspark import pipelines as dp

@dp.table(
    name="athlete_features_v2",
    comment="Athlete features V2: Core physical stats with 'is_female' derived feature and 'total_lift' label. Added lifter experience feature" 
)

def create_features_v2( primary_key_col: str = "athlete_id") -> SparkDataFrame:
    """
    Performs Feature Engineering V2 by transforming the 'howlong' text column 
    into a one-hot encoded feature.

    :param df_clean: The cleaned Spark DataFrame (output of data_clean_spark).
    :param primary_key_col: The name of the unique identifier column.
    :return: The Spark DataFrame containing Feature Set V2, ready for the Feature Store.
    """
    df_clean = spark.read.table("workspace.default.athletes_clean")
    # --- 1. Extract, Trim, and Clean the 'howlong' value ---
    df_v2 = df_clean.withColumn(
        'is_female',
        when(col('gender') == 'Female', lit(1)).otherwise(lit(0))
    )
    
    df_v2 = df_v2.withColumn(
        # Split by '|' and select the second element (index 1), then trim spaces.
        "howlong_value", 
        trim(split(col("howlong"), '\|')[1]) 
    )

    

    # --- 2. Map to Categorical Groups (Novice, Experienced, Veteran) ---
    df_v2 = df_v2.withColumn(
        "experience_group",
        when(col("howlong_value").isin("Less than 6 months", "6-12 months"), "Novice")
        .when(col("howlong_value").isin("1-2 years", "2-4 years"), "Experienced")
        .when(col("howlong_value") == "4+ years", "Veteran")
        .otherwise("Unknown") # Handles 'Decline to answer' or other unexpected values
    )
    
    df_v2 = df_v2.withColumn(
            "novice_flag",
            when(col("experience_group") == "Novice", lit(1)).otherwise(lit(0))
        ).withColumn(
            "experienced_flag",
            when(col("experience_group") == "Experienced", lit(1)).otherwise(lit(0))
        ).withColumn(
            "veteran_flag",
            when(col("experience_group") == "Veteran", lit(1)).otherwise(lit(0))
        ).withColumn(
            "unknown_flag",
            when(col("experience_group") == "Unknown", lit(1)).otherwise(lit(0))
        )

    # --- 4. Select Final Feature Store Columns ---
    df_features_v2 = df_v2.select(
        col(primary_key_col).alias("user_id"), # Renaming PK for consistency
        col("novice_flag"),
        col("experienced_flag"),
        col("veteran_flag"),
        col("unknown_flag"),
        col('is_female'),
        col('age'),
        col('weight'),
        col('height'),
        col('total_lift')  
    )
    
    
    return df_features_v2





