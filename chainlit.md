# Enterprise Agentic Data Analyst

An autonomous, multi-agent data analysis platform built to ingest, clean, analyze, visualize, and run predictive tasks on your datasets.

## Quick Start Guide

### 1. Ingestion
* Click the "Upload CSV Dataset" button or attach/drag-and-drop a CSV file directly into the chat input field.
* The system will automatically convert the file to a standard Parquet format and register its schema footprint.

### 2. Conversational Analysis
Once the dataset is ingested, type natural language commands in the chat bar:
* **Exploratory Analysis**: "Provide a summary of the dataset and show the distribution of key numerical columns."
* **Data Cleaning and Imputation**: "Impute missing values in the age column using the median."
* **Visualizations**: "Create a scatter plot of fare versus age."
* **Predictive Modeling**: "Train a model to predict survival using passenger class, sex, and age."

### 3. Session Controls
* **Switch Dataset**: Use the "Switch Dataset" button or type `/switch` to load a new file.
* **Reset Conversation**: Use the "Reset Conversation" button or type `/reset` to restore the dataset to its original shape and clear context.
* **Help**: Type `/help` to see available commands.

### 4. Performance Caching
* Identical queries run against the same schema will automatically serve from the local database cache, bypassing orchestrator planning and sandbox execution to ensure instantaneous responses.
