from pyspark import pipelines as dp
from pyspark.sql.functions import col, isnan, when, lit, sum as spark_sum
from pyspark.sql import DataFrame as SparkDataFrame


@dp.table(
    name="athletes_clean",
    comment="Cleaned athletes data"
)
def data_clean() -> SparkDataFrame:
    """
    Performs data cleaning operations on a PySpark DataFrame.

    :param df: The input Spark DataFrame.
    :return: The cleaned Spark DataFrame.
    """
    #read in data
    df = spark.read.table("workspace.default.athletes")


    # 1. Define Columns Lists
    
    # Columns required to be NOT NULL (dropna subset)
    required_cols = ['region', 'age', 'weight', 'height', 'howlong', 'gender', 'eat', 
                     'train', 'background', 'experience', 'schedule', 'deadlift', 
                     'candj', 'snatch', 'backsq']
    
    # Columns to be dropped
    drop_cols = ['affiliate', 'team', 'name', 'fran', 'helen', 'grace',
                 'filthy50', 'fgonebad', 'run400', 'run5k', 'pullups', 'train']

    # --- 2. Remove Not Relevant Columns (Drop Rows with NaNs and Drop Columns) ---
    
    # Drop rows where any of the required columns is null
    df_clean = df.na.drop(subset=required_cols)
    
    # Drop unnecessary columns
    df_clean = df_clean.drop(*drop_cols)
    
    # --- 3. Clean Survey Data (Replace 'Decline to answer|' with NULL/NaN) ---
    
    # Define columns where the decline string should be replaced
    survey_cols = ['background', 'experience', 'schedule', 'howlong', 'eat']
    decline_str = 'Decline to answer|'

    for c in survey_cols:
        df_clean = df_clean.withColumn(
            c,
            when(col(c) == decline_str, lit(None)).otherwise(col(c))
        )
        
    # Drop rows where the cleaned survey columns are null (matching your second dropna)
    df_clean = df_clean.na.drop(subset=survey_cols)
    
    # --- 4. Remove Outliers (Filtering using .where() or .filter()) ---

    # Basic physical attribute filters
    df_clean = df_clean.filter(
        (col('weight') < 1500) &
        (col('gender') != '--') &
        (col('age') >= 18) &
        (col('height') < 96) & (col('height') > 48)
    )

    # Deadlift Outlier Filter
    df_clean = df_clean.filter(
        (
            (col('deadlift') > 0) & 
            (col('deadlift') <= 1105)
        ) | (
            (col('gender') == 'Female') & 
            (col('deadlift') <= 636)
        )
    )
    
    # Other Lift Outlier Filters
    df_clean = df_clean.filter(
        (col('candj') > 0) & (col('candj') <= 395)
    ).filter(
        (col('snatch') > 0) & (col('snatch') <= 496)
    ).filter(
        (col('backsq') > 0) & (col('backsq') <= 1069)
    )

    # --- 5. Feature Engineering: Calculate total_lift ---

    df_clean = df_clean.withColumn(
        'total_lift', 
        col('deadlift') + col('candj') + col('snatch') + col('backsq')
    )
    
    return df_clean
