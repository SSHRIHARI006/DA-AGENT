from abc import ABC, abstractmethod
from typing import Dict, List

from pydantic import BaseModel


class DatasetMetadata(BaseModel):
    total_rows: int
    total_columns: int
    columns: List[str]
    column_types: Dict[str, str]
    null_counts: Dict[str, int]


class IDataExtractor(ABC):
    @abstractmethod
    def extract_metadata(self, file_path: str) -> DatasetMetadata:
        ...

    @abstractmethod
    def convert_to_parquet(self, source_path: str, destination_path: str) -> None:
        ...
