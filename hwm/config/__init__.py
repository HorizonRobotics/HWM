from importlib.resources import files
import json


def load_config(name):
    return json.loads(files(__package__).joinpath(name).read_text(encoding="utf-8"))
