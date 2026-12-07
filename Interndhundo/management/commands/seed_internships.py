import json
from pathlib import Path

import pandas as pd
from django.core.management.base import BaseCommand, CommandError

from Interndhundo.ml_model.matcher import COMPONENTS_DIR, invalidate_catalog_cache
from Interndhundo.models import Internship


class Command(BaseCommand):
    help = "Seed or update the Internship database catalog from CSV or JSON."

    def add_arguments(self, parser):
        parser.add_argument(
            "--file",
            type=str,
            default=str(COMPONENTS_DIR / "indexed_internships.csv"),
            help="Path to a CSV or JSON file containing internship listings.",
        )
        parser.add_argument(
            "--source",
            type=str,
            default="catalog",
            help="Source label stored on imported Internship rows.",
        )

    def handle(self, *args, **options):
        file_path = Path(options["file"])
        source = options["source"]

        if not file_path.exists():
            raise CommandError(f"Catalog file not found: {file_path}")

        if file_path.suffix.lower() == ".json":
            records = json.loads(file_path.read_text(encoding="utf-8"))
        elif file_path.suffix.lower() == ".csv":
            df = pd.read_csv(file_path).fillna("")
            records = df.to_dict("records")
        else:
            raise CommandError("Unsupported file format. Provide a .csv or .json file.")

        created_count = 0
        updated_count = 0

        for idx, row in enumerate(records, start=1):
            external_id = int(row.get("internship_id") or row.get("external_id") or idx)
            location = str(row.get("location") or "Remote").strip()
            raw_remote = row.get("is_remote")
            if raw_remote is None or raw_remote == "":
                is_remote = "remote" in location.lower()
            elif isinstance(raw_remote, bool):
                is_remote = raw_remote
            else:
                is_remote = str(raw_remote).strip().lower() in ("1", "true", "yes")

            defaults = {
                "title": str(row.get("title", "")).strip(),
                "company": str(row.get("company", "")).strip(),
                "location": location,
                "is_remote": is_remote,
                "stipend": str(row.get("stipend", "")).strip(),
                "duration": str(row.get("duration", "")).strip(),
                "required_skills": str(row.get("required_skills", "")).strip(),
                "description": str(row.get("description", "")).strip(),
                "apply_url": str(row.get("apply_url", "")).strip(),
                "source": str(row.get("source") or source).strip(),
                "is_active": True,
            }
            _, created = Internship.objects.update_or_create(
                external_id=external_id,
                defaults=defaults,
            )
            if created:
                created_count += 1
            else:
                updated_count += 1

        invalidate_catalog_cache()
        self.stdout.write(
            self.style.SUCCESS(
                f"Seeded internships: {created_count} created, {updated_count} updated."
            )
        )
