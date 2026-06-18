import pandas as pd

from ingestion.base import DatasetMetadata, IDataExtractor


class CSVExtractor(IDataExtractor):
    def extract_metadata(self, file_path: str) -> DatasetMetadata:
        preview_df = pd.read_csv(file_path, nrows=100, dtype_backend="numpy_nullable")
        full_df = pd.read_csv(file_path, dtype_backend="numpy_nullable")

        column_types = {}
        for column in full_df.columns:
            if column in preview_df.columns:
                column_types[column] = str(preview_df[column].dtype)
            else:
                column_types[column] = str(full_df[column].dtype)

        return DatasetMetadata(
            total_rows=len(full_df),
            total_columns=len(full_df.columns),
            columns=list(full_df.columns),
            column_types=column_types,
            null_counts={k: int(v) for k, v in full_df.isnull().sum().to_dict().items()},
        )

    def convert_to_parquet(self, source_path: str, destination_path: str) -> None:
        df = pd.read_csv(source_path, dtype_backend="numpy_nullable")

        for column in df.columns:
            if pd.api.types.is_object_dtype(df[column]):
                df[column] = df[column].astype("string")

        df.to_parquet(destination_path, index=False, engine="pyarrow")
