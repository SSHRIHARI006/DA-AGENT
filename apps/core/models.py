from django.db import models

class WorkerCache(models.Model):
    task_instruction_hash = models.CharField(max_length=64, unique=True, db_index=True)
    schema_hash = models.CharField(max_length=64, db_index=True)
    generated_code = models.TextField()
    stdout = models.TextField(blank=True)
    stderr = models.TextField(blank=True)
    exit_code = models.IntegerField()
    created_at = models.DateTimeField(auto_now_add=True)
