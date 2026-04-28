# Assignment 10 - Pinecone Airflow Pipeline

## Overview
This project implements a data pipeline using Apache Airflow and Pinecone. The pipeline processes a Medium articles dataset, generates sentence embeddings using Sentence Transformers, uploads the embeddings into Pinecone, and performs semantic search.

## Workflow
1. Load dataset from CSV
2. Preprocess data by creating metadata from title and subtitle
3. Create a Pinecone index
4. Generate embeddings using `all-MiniLM-L6-v2`
5. Upload embeddings to Pinecone
6. Run similarity search against Pinecone

## Tech Stack
- Apache Airflow
- Pinecone
- Sentence Transformers
- Pandas
- Docker

## Project Structure
```text
assignment_10_dw/
├── docker-compose.yaml
├── dags/
│   └── pinecone_dag.py
├── data/
│   └── medium_data.csv
└── README.md