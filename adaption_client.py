import os, re, pathlib
from adaption import Adaption
ROOT = pathlib.Path(__file__).parent
client = Adaption(api_key=os.environ.get("ADAPTION_API_KEY") or re.search(r"pt_live_\w+", (ROOT / "key.txt").read_text()).group())
