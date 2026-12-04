from grounding_scorecard import source_precision
import json
p=json.load(open("build/grounding-v4/manifest.json"))["release"]
g=["literary","dialogue","technical","factual"]
data=[dict(source=str(i),correct=True,genre=g[i%4]) for i in range(400)]
assert source_precision(data[:100],p)==[]
assert source_precision(data,p)[0]["passed"]
data[-1]["correct"]=False
assert not source_precision(data,p)[0]["passed"]
try:
    source_precision(data+data[:1],p)
except ValueError:
    pass
else:
    raise AssertionError("Repeated source was accepted")
print("All four statistical guard checks passed")
