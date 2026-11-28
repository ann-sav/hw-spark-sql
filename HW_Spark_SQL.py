#!/usr/bin/env python
# coding: utf-8

# In[1]:


import os
import sys

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
os.environ["SPARK_LOCAL_IP"] = "127.0.0.1"

from pyspark.sql import SparkSession

spark = (SparkSession.builder
        .master("local[*]")
        .appName("homework")
        .getOrCreate())

print("Spark запущен, python:", sys.executable)


# In[2]:


df = (spark.read
      .option("header", True)
      .option("sep", ",")
      .option("inferSchema", True)
      .csv("covid-data.csv"))


# In[3]:


df.select("iso_code", "continent", "location", "date", "total_cases", "new_cases", "population").printSchema()


# In[4]:


from pyspark.sql.functions import col

task1_top15 = (
    df.where((col("date") == "2021-03-31") & col("continent").isNotNull())
      .withColumn("percent_covid", col("total_cases") / col("population") * 100)
      .select("iso_code", col("location").alias("country"), "percent_covid")
      .orderBy(col("percent_covid").desc())
      .limit(15)
)

task1_top15.show()


# In[5]:


from pyspark.sql.functions import row_number
from pyspark.sql.window import Window

task2_top10 = (
    df.where((col("date") >= "2021-03-25") & (col("date") <= "2021-03-31") & col("continent").isNotNull())
      .withColumn("rn", row_number().over(Window.partitionBy("location").orderBy(col("new_cases").desc())))
      .where(col("rn") == 1)
      .select(col("date"), col("location").alias("country"), col("new_cases"))
      .orderBy(col("new_cases").desc())
      .limit(10)
)

task2_top10.show()


# In[6]:


from pyspark.sql.functions import lag

task3_delta = (
    df.where((col("iso_code") == "RUS") & (col("date") >= "2021-03-24") & (col("date") <= "2021-03-31"))
      .withColumn("new_cases_yesterday", lag("new_cases", 1).over(Window.partitionBy("location").orderBy("date")))
      .withColumn("delta", col("new_cases") - col("new_cases_yesterday"))
      .where(col("date") >= "2021-03-25")
      .select(col("date"), col("new_cases_yesterday"), col("new_cases").alias("new_cases_today"), col("delta"))
      .orderBy("date")
)

task3_delta.show()


# In[7]:


for name, res in [("task1_top15", task1_top15), ("task2_top10", task2_top10), ("task3_delta", task3_delta)]:
    res.coalesce(1).write.mode("overwrite").option("header", True).csv("results/" + name)
spark.stop()

