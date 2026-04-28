from airflow import DAG
from airflow.decorators import task
from airflow.models import Variable
from datetime import datetime
from io import StringIO

import pandas as pd
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone, ServerlessSpec


default_args = {
    "owner": "airflow"
}

with DAG(
    dag_id="pinecone_pipeline",
    start_date=datetime(2024, 1, 1),
    schedule=None,
    catchup=False,
    default_args=default_args,
    tags=["pinecone", "embeddings"]
) as dag:

    @task
    def load_data():
        df = pd.read_csv("/opt/airflow/data/medium_data.csv")
        return df.to_json()

    @task
    def preprocess_data(data):
        df = pd.read_json(StringIO(data))
        df["metadata"] = df.apply(
            lambda row: {
                "title": f"{str(row.get('title', ''))} {str(row.get('subtitle', ''))}".strip()
            },
            axis=1
        )
        return df.to_json()

    @task
    def create_index():
        api_key = Variable.get("PINECONE_API_KEY")
        pc = Pinecone(api_key=api_key)

        index_name = "semantic-search-fast"
        existing_indexes = [idx.name for idx in pc.list_indexes()]

        if index_name not in existing_indexes:
            pc.create_index(
                name=index_name,
                dimension=384,
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region="us-east-1")
            )

        return index_name

    @task
    def generate_embeddings(data):
        df = pd.read_json(StringIO(data))
        model = SentenceTransformer("all-MiniLM-L6-v2")

        df["values"] = df["metadata"].apply(
            lambda x: model.encode(x["title"]).tolist()
        )

        df["id"] = df.index.map(str)

        df_upsert = df[["id", "values", "metadata"]]
        return df_upsert.to_json()

    @task
    def upload_to_pinecone(data, index_name):
        df = pd.read_json(StringIO(data))

        df["id"] = df["id"].astype(str)
        df["values"] = df["values"].apply(lambda x: list(x))

        api_key = Variable.get("PINECONE_API_KEY")
        pc = Pinecone(api_key=api_key)
        index = pc.Index(index_name)

        records = []
        for _, row in df.iterrows():
            records.append({
                "id": str(row["id"]),
                "values": row["values"],
                "metadata": row["metadata"]
            })

        batch_size = 100
        total_records = len(records)

        for i in range(0, total_records, batch_size):
            batch = records[i:i + batch_size]
            index.upsert(vectors=batch)

        return f"Uploaded {total_records} records to {index_name} in batches of {batch_size}"

    @task
    def search(index_name):
        model = SentenceTransformer("all-MiniLM-L6-v2")

        api_key = Variable.get("PINECONE_API_KEY")
        pc = Pinecone(api_key=api_key)
        index = pc.Index(index_name)

        query_vector = model.encode("AI ethics").tolist()

        result = index.query(
            vector=query_vector,
            top_k=5,
            include_metadata=True,
            include_values=False
        )

        print(result)
        return str(result)

    data = load_data()
    processed = preprocess_data(data)
    index_name = create_index()
    embedded = generate_embeddings(processed)
    uploaded = upload_to_pinecone(embedded, index_name)
    search(index_name)