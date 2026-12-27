"""Viva demo for Project 1: show the Pydantic model rejecting bad records.
Run:  py demo_validation.py
"""
import importlib

from pydantic import ValidationError

etl = importlib.import_module("01_EXTRACT")        # the file name starts with a digit, so import it by name
PropertyRecord = etl.PropertyRecord

print("Fields and constraints of PropertyRecord:")
for name, field in PropertyRecord.model_fields.items():
    print(f"  {name:15} {field.annotation}  {field.metadata}")

good = {"area": 2700.0, "bedrooms": 4, "bathrooms": 4.0, "location": "Dha Defence",
        "property_type": "House", "number_floors": 1, "year_built": 2000, "price": 27000000.0}
bad_rows = [
    ("negative area",    {**good, "area": -500.0}),
    ("price is zero",    {**good, "price": 0}),
    ("empty location",   {**good, "location": ""}),
    ("negative bedrooms", {**good, "bedrooms": -2}),
]

print("\nGood record:")
print("  accepted ->", PropertyRecord(**good).model_dump())

print("\nBad records:")
for why, row in bad_rows:
    try:
        PropertyRecord(**row)
        print(f"  {why}: accepted (unexpected)")
    except ValidationError as err:
        e = err.errors()[0]
        print(f"  {why}: REJECTED -> field '{e['loc'][0]}': {e['msg']}")
